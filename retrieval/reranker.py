from contextlib import closing
from functools import cached_property
from math import isfinite
import sqlite3
from time import perf_counter

import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
from transformers import __version__ as transformers_version
from tokenizers import __version__ as tokenizers_version

from parsers.utils import stable_id


MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


class CrossEncoderReranker:
    dtype = torch.float32

    def __init__(self, retriever, *, rerank_depth=100, batch_size=32, device=None):
        if type(rerank_depth) is not int or rerank_depth < 0:
            raise ValueError("rerank_depth must be a non-negative integer")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.retriever = retriever
        self.rerank_depth = rerank_depth
        self.batch_size = batch_size
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    @cached_property
    def tokenizer(self):
        return AutoTokenizer.from_pretrained(MODEL, revision=REVISION, use_fast=True)

    @cached_property
    def model(self):
        return AutoModelForSequenceClassification.from_pretrained(
            MODEL, revision=REVISION, use_safetensors=True,
        ).to(device=self.device, dtype=self.dtype).eval()

    @cached_property
    def max_length(self):
        config = AutoConfig.from_pretrained(MODEL, revision=REVISION)
        return min(self.tokenizer.model_max_length, config.max_position_embeddings)

    @cached_property
    def cache_settings(self):
        return (MODEL, REVISION, self.max_length, "bert-pair-right-document-first-v1",
                str(self.dtype).removeprefix("torch."), transformers_version, tokenizers_version)

    def tokenize(self, query, chunks):
        encoded = self.tokenizer(
            [query] * len(chunks), [chunk["text"] for chunk in chunks],
            truncation=False, return_token_type_ids=True, verbose=False,
        )
        inputs, types, truncated = [], [], []
        for ids, segments in zip(encoded["input_ids"], encoded["token_type_ids"]):
            over = len(ids) > self.max_length
            if over:
                split = segments.index(1)
                query_end = min(split - 1, self.max_length - 2)
                doc_end = split + self.max_length - query_end - 2
                ids = ids[:query_end] + ids[split - 1:split] + ids[split:doc_end] + ids[-1:]
                segments = [0] * (query_end + 1) + [1] * (doc_end - split + 1)
            inputs.append(ids)
            types.append(segments)
            truncated.append(over)

        width = max(map(len, inputs))
        mask = [[1] * len(ids) + [0] * (width - len(ids)) for ids in inputs]
        return {
            "input_ids": torch.tensor([ids + [self.tokenizer.pad_token_id] * (width - len(ids))
                                       for ids in inputs]),
            "token_type_ids": torch.tensor([row + [0] * (width - len(row)) for row in types]),
            "attention_mask": torch.tensor(mask),
        }, truncated

    @torch.inference_mode()
    def score(self, query, chunks):
        logits, truncated = [], []
        for start in range(0, len(chunks), self.batch_size):
            inputs, clipped = self.tokenize(query, chunks[start:start + self.batch_size])
            output = self.model(**{key: value.to(self.device) for key, value in inputs.items()})
            logits.extend(output.logits[:, 0].tolist())
            truncated.extend(clipped)
        if not all(map(isfinite, logits)):
            raise ValueError("Cross-Encoder logits must be finite")
        return logits, truncated

    def cached_scores(self, path, corpus_version, query_id, query, chunks):
        chunks = {chunk["chunk_id"]: chunk for chunk in chunks}
        namespace = stable_id(self.cache_settings, corpus_version, query_id, query)
        keys = {key: stable_id(namespace, key, chunk["text"]) for key, chunk in chunks.items()}
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=600)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS logits (key TEXT PRIMARY KEY, score REAL NOT NULL, "
                       "truncated INTEGER NOT NULL) WITHOUT ROWID")
            found = {}
            for key, digest in keys.items():
                row = db.execute("SELECT score, truncated FROM logits WHERE key = ?", (digest,)).fetchone()
                if row is not None:
                    found[key] = row
            missing = [key for key in chunks if key not in found]
            seconds = 0.0
            if missing:
                start = perf_counter()
                scores, clipped = self.score(query, [chunks[key] for key in missing])
                seconds = perf_counter() - start
                db.executemany("INSERT INTO logits VALUES (?, ?, ?)", (
                    (keys[key], score, flag) for key, score, flag in zip(missing, scores, clipped)
                ))
                found.update(zip(missing, zip(scores, clipped)))
        return found, len(missing), seconds

    def rerank(self, query, candidates, k=10, *, logits=None):
        if type(k) is not int or k < 0:
            raise ValueError("k must be a non-negative integer")
        if not k or not self.rerank_depth:
            return candidates[:k]

        unique = {}
        for hit in candidates:
            unique.setdefault(hit["chunk"]["chunk_id"], hit)
        candidates = list(unique.values())
        head = candidates[:self.rerank_depth]
        if logits is None:
            logits, _ = self.score(query, [hit["chunk"] for hit in head])
        if len(head) != len(logits) or not all(map(isfinite, logits)):
            raise ValueError("Expected one finite logit per reranked candidate")

        ranked = [
            {**hit, "score": logit, "retrieval_score": hit["score"], "cross_encoder_logit": logit}
            for hit, logit in sorted(zip(head, logits), key=lambda row: row[1], reverse=True)
        ]
        tail = [{**hit, "retrieval_score": hit["score"], "cross_encoder_logit": None}
                for hit in candidates[self.rerank_depth:k]]
        return [{**hit, "rank": rank} for rank, hit in enumerate((ranked + tail)[:k], 1)]

    def search(self, query, k=10):
        if type(k) is not int or k < 0:
            raise ValueError("k must be a non-negative integer")
        if not k:
            return []
        candidates = self.retriever.search(query, k=max(k, self.rerank_depth))
        return self.rerank(query, candidates, k=k)

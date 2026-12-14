from functools import cached_property
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from sentence_transformers import SentenceTransformer
import torch

from chunking.build import MODEL, REVISION
from parsers.utils import atomic_write


def chunk_lines(chunks):
    for chunk in chunks:
        yield (json.dumps(chunk, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def corpus_hash(chunks):
    digest = sha256()
    for line in chunk_lines(chunks):
        digest.update(line)
    return digest.hexdigest()


class DenseRetrieval:
    dimension = 384

    def __init__(self, *, batch_size=64, device=None):
        self.batch_size = batch_size
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.chunks = []
        self.embeddings = np.empty((0, self.dimension), dtype=np.float32)
        self.encoding_seconds = 0.0
        self.corpus_sha256 = corpus_hash(self.chunks)
        self.encoding_device = str(self.device)

    @cached_property
    def model(self):
        return SentenceTransformer(MODEL, revision=REVISION, device=str(self.device))

    def encode(self, texts):
        return self.model.encode(
            texts, batch_size=self.batch_size, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=False,
        ).astype(np.float32, copy=False)

    def fit(self, corpus):
        chunks = list(corpus)
        if len({chunk["chunk_id"] for chunk in chunks}) != len(chunks):
            raise ValueError("Duplicate chunk_id in corpus")
        fingerprint = corpus_hash(chunks)
        texts = [chunk["text"] for chunk in chunks]
        if texts:
            _ = self.model
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        start = perf_counter()
        embeddings = self.encode(texts) if texts else np.empty((0, self.dimension), dtype=np.float32)
        if texts and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        seconds = perf_counter() - start
        self._validate(embeddings, len(chunks))
        self.chunks, self.embeddings = chunks, embeddings
        self.corpus_sha256 = fingerprint
        self.encoding_seconds = seconds if texts else 0.0
        self.encoding_device = str(self.device)
        return self

    def search(self, query, k=10):
        if type(k) is not int or k < 0:
            raise ValueError("k must be a non-negative integer")
        if not k or not self.chunks:
            return []
        return self._search(self.encode(query), k)

    def _search(self, vector, k):
        return self._rank(self._scores(vector), k)

    def score_vector(self, vector):
        return None, self._scores(vector)

    def rank_vector(self, rows, scores, k):
        return self._rank(scores, k)

    def _scores(self, vector):
        return self.embeddings @ vector

    def _rank(self, scores, k):
        if not k or not len(scores):
            return []
        k = min(k, len(scores))
        if k == len(scores):
            top = np.arange(k)
        else:
            cutoff = np.partition(scores, len(scores) - k)[-k]
            higher = np.flatnonzero(scores > cutoff)
            tied = np.flatnonzero(scores == cutoff)[:k - len(higher)]
            top = np.concatenate((higher, tied))
        top = top[np.lexsort((top, -scores[top]))]
        return [
            {"rank": rank, "score": float(scores[i]), "chunk": self.chunks[i]}
            for rank, i in enumerate(top, 1)
        ]

    @classmethod
    def _validate(cls, embeddings, count):
        if embeddings.shape != (count, cls.dimension) or embeddings.dtype != np.float32:
            raise ValueError("Invalid dense embedding shape or dtype")
        for start in range(0, count, 8192):
            block = embeddings[start:start + 8192]
            if not np.isfinite(block).all() or not np.allclose(
                np.linalg.norm(block, axis=1), 1, atol=1e-5, rtol=0,
            ):
                raise ValueError("Dense embeddings must be finite unit vectors")

    def save(self, path):
        if corpus_hash(self.chunks) != self.corpus_sha256:
            raise ValueError("Dense index chunks changed after encoding")
        metadata = {
            "version": 1, "model": MODEL, "revision": REVISION,
            "corpus_sha256": self.corpus_sha256, "count": len(self.chunks),
            "encoding_seconds": self.encoding_seconds, "encoding_device": self.encoding_device,
        }

        def write(file):
            with ZipFile(file, "w") as archive:
                archive.writestr("metadata.json", json.dumps(metadata))
                with archive.open("embeddings.npy", "w") as vectors:
                    np.save(vectors, self.embeddings, allow_pickle=False)
                info = ZipInfo("chunks.jsonl")
                info.compress_type = ZIP_DEFLATED
                with archive.open(info, "w") as rows:
                    for line in chunk_lines(self.chunks):
                        rows.write(line)

        atomic_write(Path(path), write, "wb")

    @classmethod
    def load(cls, path, *, corpus=None, batch_size=64, device=None):
        with ZipFile(path) as archive:
            metadata = json.loads(archive.read("metadata.json"))
            if (metadata["version"], metadata["model"], metadata["revision"]) != (1, MODEL, REVISION):
                raise ValueError("Incompatible dense index model or format")
            with archive.open("chunks.jsonl") as file:
                chunks = list(map(json.loads, file))
            if (len(chunks) != metadata["count"]
                    or len({chunk["chunk_id"] for chunk in chunks}) != len(chunks)
                    or corpus_hash(chunks) != metadata["corpus_sha256"]):
                raise ValueError("Dense index corpus metadata does not match its chunks")
            if corpus is not None:
                chunks = list(corpus)
                if corpus_hash(chunks) != metadata["corpus_sha256"]:
                    raise ValueError("Dense index does not match the requested corpus")
            with archive.open("embeddings.npy") as file:
                embeddings = np.load(file, allow_pickle=False)
        cls._validate(embeddings, len(chunks))
        dense = cls(batch_size=batch_size, device=device)
        dense.chunks, dense.embeddings = chunks, embeddings
        dense.corpus_sha256 = metadata["corpus_sha256"]
        dense.encoding_seconds = metadata["encoding_seconds"]
        dense.encoding_device = metadata["encoding_device"]
        return dense

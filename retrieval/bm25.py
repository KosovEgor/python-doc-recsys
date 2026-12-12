from collections import Counter, defaultdict
from heapq import nsmallest
import json
from math import isfinite, log1p
from pathlib import Path
import re

from parsers.utils import atomic_write


def tokenize(text):
    return re.findall(r"\w+", text.lower())


class BM25:
    def __init__(self, k1=1.2, b=0.75):
        if not isfinite(k1) or k1 < 0 or not 0 <= b <= 1:
            raise ValueError("Require k1 >= 0 and 0 <= b <= 1")
        self.k1 = k1
        self.b = b
        self.chunks = []
        self.inverted = {}
        self.doc_lengths = []
        self.avgdl = 0.0

    def fit(self, corpus):
        chunks = []
        inverted = defaultdict(list)
        doc_lengths = []
        for doc_id, chunk in enumerate(corpus):
            tokens = tokenize(chunk["text"])
            chunks.append(chunk)
            doc_lengths.append(len(tokens))
            for term, tf in Counter(tokens).items():
                inverted[term].append((doc_id, tf))
        self.chunks = chunks
        self.inverted = dict(inverted)
        self.doc_lengths = doc_lengths
        self.avgdl = sum(doc_lengths) / len(doc_lengths) if doc_lengths else 0.0
        return self

    def search(self, query, k=10):
        if type(k) is not int or k < 0:
            raise ValueError("k must be a non-negative integer")
        if k == 0:
            return []
        scores = defaultdict(float)
        n = len(self.chunks)
        for term, query_tf in Counter(tokenize(query)).items():
            docs = self.inverted.get(term)
            if not docs:
                continue
            idf = log1p((n - len(docs) + 0.5) / (len(docs) + 0.5))
            for doc_id, tf in docs:
                length = self.doc_lengths[doc_id] / self.avgdl
                norm = self.k1 * (1 - self.b + self.b * length)
                scores[doc_id] += query_tf * idf * tf * (self.k1 + 1) / (tf + norm)
        top = nsmallest(k, scores.items(), key=lambda item: (-item[1], item[0]))
        return [
            {"rank": rank, "score": score, "chunk": self.chunks[doc_id]}
            for rank, (doc_id, score) in enumerate(top, 1)
        ]

    def save(self, path):
        index = {
            "k1": self.k1, "b": self.b, "chunks": self.chunks,
            "inverted": self.inverted, "doc_lengths": self.doc_lengths, "avgdl": self.avgdl,
        }
        atomic_write(Path(path), lambda file: json.dump(
            index, file, ensure_ascii=False, separators=(",", ":"),
        ))

    @classmethod
    def load(cls, path):
        with Path(path).open(encoding="utf-8") as file:
            index = json.load(file)
        bm25 = cls(k1=index["k1"], b=index["b"])
        bm25.chunks = index["chunks"]
        bm25.inverted = index["inverted"]
        bm25.doc_lengths = index["doc_lengths"]
        bm25.avgdl = index["avgdl"]
        return bm25

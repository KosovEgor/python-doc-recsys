from collections import defaultdict
from math import isfinite

import numpy as np


def normalize(scores, method):
    scores = np.asarray(scores, dtype=np.float64)
    if not scores.size:
        return scores
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")
    low, high = scores.min(), scores.max()
    if low == high:
        return np.zeros_like(scores)
    if method == "minmax":
        center, scale = low, high - low
    else:
        center, scale = scores.mean(), scores.std()
    return (scores - center) / scale if scale else np.zeros_like(scores)


def fuse(candidates, k=10, *, depth=100, method="rrf", c=60, alpha=0.5, normalization="minmax"):
    if type(k) is not int or k < 0:
        raise ValueError("k must be a non-negative integer")
    if type(depth) is not int or depth < 1:
        raise ValueError("depth must be a positive integer")
    if method not in ("rrf", "convex") or normalization not in ("minmax", "zscore"):
        raise ValueError("Unknown fusion method or normalization")
    if not isfinite(c) or c < 0 or not 0 <= alpha <= 1:
        raise ValueError("Require finite c >= 0 and 0 <= alpha <= 1")
    if not k:
        return []

    bm25, dense, raw = candidates
    if method == "rrf":
        scores = defaultdict(float)
        for ranking in (bm25, dense):
            ranks = {}
            for rank, key in enumerate(ranking[:depth], 1):
                ranks.setdefault(key, rank)
            for key, rank in ranks.items():
                scores[key] += 1 / (c + rank)
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]

    keys = list(dict.fromkeys(bm25[:depth] + dense[:depth]))
    if not keys:
        return []
    bm25_scores, dense_scores, bm25_rows, dense_rows = zip(*(raw[key] for key in keys))
    scores = (alpha * normalize(bm25_scores, normalization)
              + (1 - alpha) * normalize(dense_scores, normalization))
    if alpha == 1:
        order = sorted((i for i in range(len(keys)) if bm25_scores[i] > 0),
                       key=lambda i: (-bm25_scores[i], bm25_rows[i]))
    elif alpha == 0:
        order = sorted(range(len(keys)), key=lambda i: (-dense_scores[i], dense_rows[i]))
    else:
        order = sorted(range(len(keys)), key=lambda i: (-scores[i], keys[i]))
    return [(keys[i], float(scores[i])) for i in order[:k]]


class HybridRetrieval:
    def __init__(self, bm25, dense, *, depth=100, method="rrf", c=60, alpha=0.5,
                 normalization="minmax"):
        self.bm25 = bm25
        self.dense = dense
        self.settings = dict(depth=depth, method=method, c=c, alpha=alpha, normalization=normalization)
        fuse(([], [], {}), k=0, **self.settings)
        self.bm25_rows = {chunk["chunk_id"]: i for i, chunk in enumerate(bm25.chunks)}
        self.dense_rows = {chunk["chunk_id"]: i for i, chunk in enumerate(dense.chunks)}
        if (len(self.bm25_rows) != len(bm25.chunks) or len(self.dense_rows) != len(dense.chunks)
                or self.bm25_rows.keys() != self.dense_rows.keys()):
            raise ValueError("BM25 and Dense must index the same unique chunk IDs")

    def candidates(self, query, *, with_scores=True):
        if not self.dense_rows:
            return [], [], {}
        depth = self.settings["depth"]
        bm25_scores = self.bm25._scores(query)
        dense_scores = self.dense._scores(self.dense.encode(query))
        bm25 = [hit["chunk"]["chunk_id"] for hit in self.bm25._rank(bm25_scores, depth)]
        dense = [hit["chunk"]["chunk_id"] for hit in self.dense._rank(dense_scores, depth)]
        raw = {}
        if with_scores:
            for key in dict.fromkeys(bm25 + dense):
                bm25_row, dense_row = self.bm25_rows[key], self.dense_rows[key]
                raw[key] = (bm25_scores.get(bm25_row, 0.0), float(dense_scores[dense_row]),
                            bm25_row, dense_row)
        return bm25, dense, raw

    def rank(self, candidates, k=10):
        return [
            {"rank": rank, "score": score, "chunk": self.dense.chunks[self.dense_rows[key]]}
            for rank, (key, score) in enumerate(fuse(candidates, k, **self.settings), 1)
        ]

    def search(self, query, k=10):
        if type(k) is not int or k < 0:
            raise ValueError("k must be a non-negative integer")
        if not k:
            return []
        return self.rank(self.candidates(query, with_scores=self.settings["method"] == "convex"), k)

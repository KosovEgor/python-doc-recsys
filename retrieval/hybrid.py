from collections import defaultdict
from math import isfinite
from time import perf_counter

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

    def candidates(self, query, *, with_scores=True, timings=None):
        if not self.dense_rows:
            return [], [], {}
        depth = self.settings["depth"]
        start = perf_counter()
        bm25_scores = self.bm25._scores(query)
        bm25 = [hit["chunk"]["chunk_id"] for hit in self.bm25._rank(bm25_scores, depth)]
        sparse_done = perf_counter()
        vector = self.dense.encode(query)
        encode_done = perf_counter()
        rows, scores = self.dense.score_vector(vector)
        dense = [hit["chunk"]["chunk_id"] for hit in self.dense.rank_vector(rows, scores, depth)]
        vector_done = perf_counter()
        raw = {}
        extra, extra_ms = 0, 0.0
        if with_scores:
            keys = list(dict.fromkeys(bm25 + dense))
            pool_rows = np.array([self.dense_rows[key] for key in keys], dtype=np.intp)
            if rows is None:
                values = scores[pool_rows]
            else:
                positions = np.full(len(self.dense_rows), -1, dtype=np.int32)
                positions[rows] = np.arange(len(rows), dtype=np.int32)
                found = positions[pool_rows]
                missing = found < 0
                values = np.empty(len(keys), dtype=np.float32)
                values[~missing] = scores[found[~missing]]
                missing_rows = pool_rows[missing]
                extra = len(missing_rows)
                if extra:
                    extra_start = perf_counter()
                    values[missing] = self.dense.embeddings[missing_rows] @ vector
                    extra_ms = (perf_counter() - extra_start) * 1000
            raw = {key: (bm25_scores.get(self.bm25_rows[key], 0.0), float(value),
                         self.bm25_rows[key], row)
                   for key, row, value in zip(keys, pool_rows.tolist(), values)}
        if timings is not None:
            timings.update(bm25_ms=(sparse_done - start) * 1000, encode_ms=(encode_done - sparse_done) * 1000,
                           vector_ms=(vector_done - encode_done) * 1000, extra_ms=extra_ms,
                           scanned=len(scores), extra=extra)
        return bm25, dense, raw

    def rank(self, candidates, k=10):
        return [
            {"rank": rank, "score": score, "chunk": self.dense.chunks[self.dense_rows[key]]}
            for rank, (key, score) in enumerate(fuse(candidates, k, **self.settings), 1)
        ]

    def search(self, query, k=10, *, timings=None):
        if type(k) is not int or k < 0:
            raise ValueError("k must be a non-negative integer")
        if not k:
            return []
        candidates = self.candidates(query, with_scores=self.settings["method"] == "convex", timings=timings)
        start = perf_counter()
        hits = self.rank(candidates, k)
        if timings is not None:
            timings["fusion_ms"] = (perf_counter() - start) * 1000
        return hits

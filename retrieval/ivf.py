from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.cluster import MiniBatchKMeans

from chunking.build import MODEL, REVISION
from parsers.utils import atomic_write


TRAINING = dict(init="k-means++", n_init=1, init_size=4096, batch_size=2048, max_iter=10,
                max_no_improvement=15, reassignment_ratio=0.01, tol=0.0, compute_labels=False)
ASSIGN_BATCH_SIZE = 4096


class IVFRetrieval:
    def __init__(self, dense, nlist, nprobe=1, *, seed=20260605):
        self.dense = dense
        self.embeddings, self.chunks = dense.embeddings, dense.chunks
        if (self.embeddings.ndim != 2 or self.embeddings.dtype != np.float32
                or len(self.embeddings) != len(self.chunks)
                or len(self.chunks) > np.iinfo(np.int32).max or not self.embeddings.shape[1]):
            raise ValueError("Invalid Dense matrix or chunk metadata")
        if type(nlist) is not int or not 1 <= nlist <= len(self.chunks):
            raise ValueError("nlist must be between 1 and the corpus size")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        self.nlist, self.nprobe, self.seed = nlist, nprobe, seed
        self._probe_count(nprobe)
        self.centroids = None

    def _probe_count(self, nprobe):
        nprobe = self.nprobe if nprobe is None else nprobe
        if type(nprobe) is not int or not 1 <= nprobe <= self.nlist:
            raise ValueError("nprobe must be between 1 and nlist")
        return nprobe

    def _dense_id(self):
        chunks = [chunk["chunk_id"] for chunk in self.chunks]
        if len(set(chunks)) != len(chunks):
            raise ValueError("Duplicate chunk_id in Dense index")
        return {
            "model": MODEL, "revision": REVISION, "shape": list(self.embeddings.shape),
            "corpus_sha256": self.dense.corpus_sha256,
            "chunk_order_sha256": sha256(json.dumps(chunks).encode()).hexdigest(),
            "vectors_sha256": sha256(memoryview(np.ascontiguousarray(self.embeddings))).hexdigest(),
        }

    def fit(self):
        start = perf_counter()
        vectors = self.embeddings
        trainer = MiniBatchKMeans(n_clusters=self.nlist, random_state=self.seed, **TRAINING)
        centroids = np.ascontiguousarray(trainer.fit(vectors).cluster_centers_, dtype=np.float32)
        norms = np.sum(centroids * centroids, axis=1)
        labels = np.empty(len(vectors), dtype=np.int32)
        for start_row in range(0, len(vectors), ASSIGN_BATCH_SIZE):
            stop = min(start_row + ASSIGN_BATCH_SIZE, len(vectors))
            distances = norms - 2 * (vectors[start_row:stop] @ centroids.T)
            labels[start_row:stop] = distances.argmin(axis=1)
        rows = np.argsort(labels, kind="stable").astype(np.int32)
        offsets = np.empty(self.nlist + 1, dtype=np.int32)
        offsets[0] = 0
        np.cumsum(np.bincount(labels, minlength=self.nlist), out=offsets[1:])
        self.centroids, self.centroid_norms = centroids, norms
        self.rows, self.offsets = rows, offsets
        self.build_seconds = perf_counter() - start
        return self

    def candidates(self, vector, nprobe=None):
        nprobe = self._probe_count(nprobe)
        if self.centroids is None:
            raise ValueError("Build or load the IVF index first")
        vector = np.asarray(vector, dtype=np.float32)
        if vector.shape != (self.embeddings.shape[1],) or not np.isfinite(vector).all():
            raise ValueError("Invalid query vector")
        distances = self.centroid_norms - 2 * (self.centroids @ vector)
        nearest = np.argsort(distances, kind="stable")[:nprobe]
        return np.concatenate([self.rows[self.offsets[i]:self.offsets[i + 1]] for i in nearest])

    def encode(self, query):
        return self.dense.encode(query)

    def score_vector(self, vector, *, nprobe=None):
        rows = self.candidates(vector, nprobe)
        return rows, self.embeddings[rows] @ np.asarray(vector, dtype=np.float32)

    def search_vector(self, vector, k=10, *, nprobe=None):
        if type(k) is not int or k < 0:
            raise ValueError("k must be a non-negative integer")
        if not k:
            return []
        rows, scores = self.score_vector(vector, nprobe=nprobe)
        return self.rank_vector(rows, scores, k)

    def rank_vector(self, rows, scores, k):
        k = min(k, len(rows))
        if not k:
            return []
        if k == len(rows):
            top = np.arange(k)
        else:
            cutoff = np.partition(scores, len(scores) - k)[-k]
            higher = np.flatnonzero(scores > cutoff)
            tied = np.flatnonzero(scores == cutoff)
            tied = tied[np.argsort(rows[tied])[:k - len(higher)]]
            top = np.concatenate((higher, tied))
        top = top[np.lexsort((rows[top], -scores[top]))]
        return [
            {"rank": rank, "score": float(scores[i]), "chunk": self.chunks[rows[i]]}
            for rank, i in enumerate(top, 1)
        ]

    def search(self, query, k=10, *, nprobe=None):
        if type(k) is not int or k < 0:
            raise ValueError("k must be a non-negative integer")
        if not k:
            return []
        return self.search_vector(self.dense.encode(query), k, nprobe=nprobe)

    def save(self, path):
        if self.centroids is None:
            raise ValueError("Build the IVF index before saving")
        metadata = {
            "version": 1, "dense": self._dense_id(), "nlist": self.nlist, "seed": self.seed,
            "training": TRAINING, "sklearn": sklearn_version, "assign_batch_size": ASSIGN_BATCH_SIZE,
            "build_seconds": self.build_seconds,
        }
        atomic_write(Path(path), lambda file: np.savez_compressed(
            file, metadata=json.dumps(metadata), centroids=self.centroids,
            rows=self.rows, offsets=self.offsets,
        ), "wb")

    @classmethod
    def load(cls, path, dense, *, nprobe=1):
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(archive["metadata"].item())
            centroids, rows, offsets = archive["centroids"], archive["rows"], archive["offsets"]
        if metadata["version"] != 1:
            raise ValueError("Unknown IVF index format")
        ivf = cls(dense, metadata["nlist"], nprobe, seed=metadata["seed"])
        if metadata["dense"] != ivf._dense_id():
            raise ValueError("IVF index does not match the Dense index")
        if (metadata["training"] != TRAINING or metadata["sklearn"] != sklearn_version
                or metadata["assign_batch_size"] != ASSIGN_BATCH_SIZE):
            raise ValueError("IVF build settings do not match")
        count, dimension = ivf.embeddings.shape
        if (centroids.shape != (ivf.nlist, dimension) or centroids.dtype != np.float32
                or not np.isfinite(centroids).all() or rows.dtype != np.int32
                or rows.shape != (count,) or not np.array_equal(np.sort(rows), np.arange(count))
                or offsets.dtype != np.int32 or offsets.shape != (ivf.nlist + 1,)
                or offsets[0] != 0 or offsets[-1] != count or np.any(offsets[1:] < offsets[:-1])):
            raise ValueError("Invalid IVF index arrays")
        ivf.centroids, ivf.centroid_norms = centroids, np.sum(centroids * centroids, axis=1)
        ivf.rows, ivf.offsets = rows, offsets
        ivf.build_seconds = metadata["build_seconds"]
        return ivf

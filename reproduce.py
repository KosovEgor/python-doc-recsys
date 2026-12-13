import argparse
from copy import copy
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from random import Random
import subprocess
from time import perf_counter
from zipfile import BadZipFile

import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits
import torch

from chunking.build import MODEL, REVISION, build_corpus
from evaluation.evaluate import summarize
from evaluation.metrics import ranking_metrics
from parsers.download import download_docs
from parsers.parse import parse_docs
from parsers.utils import DATA, SOURCES, atomic_write, parsed_path
from retrieval.bm25 import BM25
from retrieval.dense import DenseRetrieval, corpus_hash
from retrieval.hybrid import HybridRetrieval
from retrieval.ivf import IVFRetrieval


SEED = 20260605
K = 100
WARMUP = 3
REPEATS = 5
CONFIG = dict(strategy="html_headers", chunk_size=192, overlap=32, max_header_tokens=48)
CORPUS_SHA256 = "e8dbd76858deaa8557d3c1764465d5221bc4292efd2f48f45a834ab62721f045"
CACHE_ERRORS = (ValueError, KeyError, EOFError, BadZipFile)
PREFIX = "reproduction_validation"


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        yield from map(json.loads, file)


def find_corpus(data_dir, golden):
    expected = dict(
        **CONFIG, sample=False, sources=golden["documentation_versions"],
        parsed_sha256=golden["parsed_sha256"], tokenizer=MODEL, tokenizer_revision=REVISION,
        page_count=8859, chunk_count=148962,
    )
    for manifest_path in sorted((data_dir / "corpus").glob("*/manifest.json")):
        path = manifest_path.with_name("corpus.jsonl")
        if not path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if any(manifest.get(key) != value for key, value in expected.items()):
                continue
            chunks = list(read_jsonl(path))
        except ValueError:
            continue
        if len(chunks) == expected["chunk_count"] and corpus_hash(chunks) == CORPUS_SHA256:
            return path.parent, chunks
    return None


def prepare_corpus(data_dir, golden):
    stages = {}
    start = perf_counter()
    cached = find_corpus(data_dir, golden)
    if cached is not None:
        return *cached, {"corpus": "reused", "corpus_seconds": perf_counter() - start}

    def mismatched_sources():
        mismatches = []
        for source in SOURCES:
            path = parsed_path(source, data_dir=data_dir)
            if path.is_file():
                with path.open("rb") as file:
                    if hashlib.file_digest(file, "sha256").hexdigest() == golden["parsed_sha256"][source]:
                        continue
            mismatches.append(source)
        return mismatches

    sources = mismatched_sources()
    if sources:
        start = perf_counter()
        download_docs(sources, data_dir=data_dir)
        stages["download_seconds"] = perf_counter() - start
        start = perf_counter()
        parse_docs(sources, data_dir=data_dir)
        stages["parse_seconds"] = perf_counter() - start
        sources = mismatched_sources()
        if sources:
            raise ValueError(f"Контрольные суммы документации отличаются от Golden Set 2.2.0: {', '.join(sources)}")

    start = perf_counter()
    build_corpus(**CONFIG, data_dir=data_dir)
    built = find_corpus(data_dir, golden)
    if built is None:
        raise ValueError("Собранный корпус не совпадает с корпусом Golden Set 2.2.0")
    return *built, {**stages, "corpus": "built", "corpus_seconds": perf_counter() - start}


def load_cached_index(folder, name, load):
    for path in (folder / "reproduction" / name, folder / name):
        if path.is_file():
            try:
                return load(path), path
            except CACHE_ERRORS:
                continue
    return None


def load_bm25(path, corpus, tokenizer, b):
    index = BM25.load(path)
    if (index.tokenizer, index.k1, index.b) != (tokenizer, 1.2, b) or index.chunks != corpus:
        raise ValueError("Несовместимый индекс BM25")
    index.chunks = corpus
    return index


def load_ivf(path, dense):
    index = IVFRetrieval.load(path, dense)
    if (index.nlist, index.seed) != (1024, SEED):
        raise ValueError("Несовместимый индекс IVF")
    return index


def load_or_build(folder, name, load, build):
    start = perf_counter()
    cache = folder / "reproduction" / name
    cached = load_cached_index(folder, name, load)
    if cached is not None:
        index, path = cached
        return index, {"status": "reused", "path": str(path), "seconds": perf_counter() - start}
    index = build()
    index.save(cache)
    return index, {"status": "built", "path": str(cache), "seconds": perf_counter() - start}


def timed_search(index, text):
    profile = {}
    start = perf_counter()
    if isinstance(index, IVFRetrieval):
        rows, scores = index.score_vector(index.encode(text))
        hits = index.rank_vector(rows, scores, K)
        profile.update(scanned=len(rows), extra=0)
    elif isinstance(index, HybridRetrieval) and isinstance(index.dense, IVFRetrieval):
        hits = index.search(text, K, timings=profile)
    else:
        hits = index.search(text, K)
    return hits, (perf_counter() - start) * 1000, profile


def evaluate_systems(systems, queries, qrels, vector_count, ivf_memory):
    rng = Random(SEED)
    warmup = rng.sample(queries, WARMUP)
    for index in systems.values():
        for query in warmup:
            timed_search(index, query["query"])

    rankings, profiles, latencies = {}, {}, {}
    for _ in range(REPEATS):
        order = rng.sample(queries, len(queries))
        for name in rng.sample(list(systems), len(systems)):
            for query in order:
                key = name, query["query_id"]
                hits, latency, profile = timed_search(systems[name], query["query"])
                ranking = [hit["chunk"]["chunk_id"] for hit in hits]
                if ranking != rankings.setdefault(key, ranking):
                    raise ValueError(f"Выдача изменилась между повторами: {key}")
                profiles[key] = profile
                latencies.setdefault(key, []).append(latency)

    rows, summary = [], []
    for name in systems:
        system_rows = []
        for query in queries:
            query_id = query["query_id"]
            key = name, query_id
            ranking, profile, samples = rankings[key], profiles[key], latencies[key]
            row = {
                "query_id": query_id, "query": query["query"],
                **ranking_metrics(ranking, qrels[query_id]), "latency_ms": sum(samples) / len(samples),
            }
            if profile:
                backend = "Dense IVF " + name.rsplit(" ", 1)[-1]
                ann, exact = rankings[backend, query_id], rankings["Dense Exact", query_id]
                row["ANN Recall@100"] = len(set(ann).intersection(exact)) / len(exact)
                row["IVF scanned fraction"] = profile["scanned"] / vector_count
                row["Vector work fraction"] = (profile["scanned"] + profile["extra"]) / vector_count
                row["IVF extra memory (MiB)"] = ivf_memory
                if name.startswith("Hybrid"):
                    exact_hybrid = rankings["Hybrid Min-Max Exact", query_id]
                    row["Hybrid overlap@100"] = len(set(ranking).intersection(exact_hybrid)) / len(exact_hybrid)
            system_rows.append(row)
            rows.append({
                "system": name, **row, "source": query["source"], "query_type": query["query_type"],
                "latency_samples_ms": json.dumps(samples), "ranking": json.dumps(ranking),
            })
        scores = summarize(pd.DataFrame(system_rows))
        samples = pd.Series([ms for query in queries for ms in latencies[name, query["query_id"]]])
        scores["Latency p50 (ms)"], scores["Latency p95 (ms)"] = samples.quantile([0.50, 0.95])
        summary.append({"system": name, **scores.to_dict()})
    return pd.DataFrame(summary), pd.DataFrame(rows)


def main():
    cli = argparse.ArgumentParser(description="Воспроизвести результаты на validation Golden Set 2.2.0.")
    cli.add_argument("--data-dir", type=Path, default=DATA, help="Каталог данных и результатов")
    data_dir = cli.parse_args().data_dir.resolve()
    start = perf_counter()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    gold = DATA / "golden_set"
    golden = json.loads((gold / "manifest.json").read_text(encoding="utf-8"))
    if (golden["golden_set_version"], golden["split_seed"]) != ("2.2.0", SEED):
        raise ValueError("Нужен Golden Set 2.2.0 с seed 20260605")
    queries = list(read_jsonl(gold / "queries.jsonl"))
    validation = sorted((row for row in queries if row["split"] == "validation"), key=lambda row: row["query_id"])
    qrels = {row["query_id"]: {} for row in validation}
    qrel_path = golden["qrels"]["html_headers_192_32"]["path"]
    judgments = list(read_jsonl(gold / qrel_path))
    for row in judgments:
        if row["query_id"] in qrels:
            qrels[row["query_id"]][row["chunk_id"]] = row["relevance"]
    if (len(queries) != 100 or sum(row["split"] == "test" for row in queries) != 60
            or len(validation) != 40 or len(qrels) != 40 or len(judgments) != 2388
            or not all(qrels.values())):
        raise ValueError("Не совпадают размеры запросов или разметки Golden Set 2.2.0")

    folder, corpus, stages = prepare_corpus(data_dir, golden)
    chunk_ids = {chunk["chunk_id"] for chunk in corpus}
    if any(not rels.keys() <= chunk_ids for rels in qrels.values()):
        raise ValueError("В корпусе отсутствуют чанки из validation-разметки")

    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    systems, caches = {}, {}

    with threadpool_limits(limits=1, user_api="blas"), threadpool_limits(limits=4, user_api="openmp"):
        for name, tokenizer, b, file in [
            ("BM25 baseline", "word", 0.75, "bm25.json"),
            ("BM25 optimized", "combined", 0.5, "bm25_optimized.json"),
        ]:
            systems[name], caches[name] = load_or_build(
                folder, file, lambda path: load_bm25(path, corpus, tokenizer, b),
                lambda: BM25(tokenizer=tokenizer, k1=1.2, b=b).fit(corpus),
            )
        dense, caches["Dense"] = load_or_build(
            folder, "dense.zip", lambda path: DenseRetrieval.load(path, corpus=corpus, device="cpu"),
            lambda: DenseRetrieval(device="cpu").fit(corpus),
        )
        ivf, caches["IVF"] = load_or_build(
            folder, f"ivf/ivf_1024_{SEED}.npz", lambda path: load_ivf(path, dense),
            lambda: IVFRetrieval(dense, 1024, seed=SEED).fit(),
        )
        backends = {"Exact": dense}
        for nprobe in (32, 64):
            backend = copy(ivf)
            backend.nprobe = nprobe
            backends[f"IVF 1024/{nprobe}"] = backend
        systems.update({f"Dense {name}": index for name, index in backends.items()})
        bm25 = systems["BM25 optimized"]
        minmax = dict(method="convex", alpha=0.60, normalization="minmax")
        systems["Hybrid RRF Exact"] = HybridRetrieval(bm25, dense, depth=K, method="rrf", c=40)
        systems["Hybrid Min-Max Exact"] = HybridRetrieval(bm25, dense, depth=K, **minmax)
        systems["Hybrid Z-score Exact"] = HybridRetrieval(
            bm25, dense, depth=K, method="convex", alpha=0.55, normalization="zscore",
        )
        for name in ("IVF 1024/32", "IVF 1024/64"):
            systems[f"Hybrid Min-Max {name}"] = HybridRetrieval(bm25, backends[name], depth=K, **minmax)

        _ = dense.model
        ivf_memory = sum(array.nbytes for array in (ivf.rows, ivf.offsets, ivf.centroids, ivf.centroid_norms)) / 2**20
        summary, rows = evaluate_systems(systems, validation, qrels, len(corpus), ivf_memory)
        pools = [{key: value for key, value in pool.items() if key != "filepath"} for pool in threadpool_info()]

    hardware = {"cpu": platform.processor(), "logical_cpus": os.cpu_count()}
    if platform.system() == "Darwin":
        info = subprocess.run(["system_profiler", "SPHardwareDataType", "-json"], capture_output=True, text=True)
        if info.returncode == 0:
            mac = json.loads(info.stdout)["SPHardwareDataType"][0]
            hardware.update(cpu=mac.get("chip_type", hardware["cpu"]), memory=mac.get("physical_memory"))
    if platform.system() in ("Darwin", "Linux"):
        from resource import RUSAGE_SELF, getrusage

        peak_rss = getrusage(RUSAGE_SELF).ru_maxrss
        hardware["peak_rss_mib"] = peak_rss / (2**20 if platform.system() == "Darwin" else 2**10)
    packages = (
        "beautifulsoup4", "requests", "numpy", "pandas", "torch", "transformers",
        "sentence-transformers", "tokenizers", "huggingface-hub", "scikit-learn", "scipy", "threadpoolctl",
    )
    metadata = {
        "golden_set": "2.2.0", "split": "validation", "seed": SEED, "queries": len(validation),
        "warmup_per_system": WARMUP, "repeats": REPEATS, "corpus_sha256": CORPUS_SHA256,
        "model": MODEL, "revision": REVISION, "encoder_device": str(dense.device),
        "dense_build_device": dense.encoding_device, "dense_encoding_seconds": dense.encoding_seconds,
        "ivf_training_seconds": ivf.build_seconds, "elapsed_seconds": perf_counter() - start,
        "tokenizers_parallelism": os.environ["TOKENIZERS_PARALLELISM"],
        "python": platform.python_version(), "platform": platform.platform(),
        "hardware": hardware, "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(), "threadpools": pools,
        "packages": {package: version(package) for package in packages}, "stages": stages, "indexes": caches,
    }
    output = data_dir / "evaluation"
    atomic_write(output / f"{PREFIX}_summary.csv", lambda file: summary.to_csv(file, index=False))
    atomic_write(output / f"{PREFIX}_per_query.csv", lambda file: rows.to_csv(file, index=False))
    atomic_write(output / f"{PREFIX}_environment.json", lambda file: json.dump(metadata, file, indent=2))
    print(summary.round(4).to_string(index=False, na_rep="—"))


if __name__ == "__main__":
    main()

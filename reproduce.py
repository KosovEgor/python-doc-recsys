import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter
from zipfile import BadZipFile

from threadpoolctl import threadpool_info, threadpool_limits
import torch

from chunking.build import MODEL, REVISION, build_corpus
from evaluation.final_test import CONFIG as FINAL_CONFIG, DEFAULT_OUTPUT, finalize, load_config, run
from evaluation.final_validation import GOLD, SEED, read_rows
from parsers.download import download_docs
from parsers.parse import parse_docs
from parsers.utils import DATA, SOURCES, atomic_write, parsed_path
from retrieval.bm25 import BM25
from retrieval.dense import DenseRetrieval, corpus_hash
from retrieval.ivf import IVFRetrieval
from retrieval.reranker import MODEL as CE_MODEL, REVISION as CE_REVISION


CONFIG = dict(strategy="html_headers", chunk_size=192, overlap=32, max_header_tokens=48)
CORPUS_SHA256 = "e8dbd76858deaa8557d3c1764465d5221bc4292efd2f48f45a834ab62721f045"
CACHE_ERRORS = (ValueError, KeyError, EOFError, BadZipFile)
BM25_CONFIGS = {
    "BM25 original": ("bm25.json", "word", 0.75),
    "BM25 optimized": ("bm25_optimized.json", "combined", 0.5),
}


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
            chunks = list(read_rows(path))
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
            raise ValueError(f"Контрольные суммы документации отличаются от Golden Set 2.3.0: {', '.join(sources)}")

    start = perf_counter()
    build_corpus(**CONFIG, data_dir=data_dir)
    built = find_corpus(data_dir, golden)
    if built is None:
        raise ValueError("Собранный корпус не совпадает с корпусом Golden Set 2.3.0")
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


def load_ivf(path, dense, cfg):
    index = IVFRetrieval.load(path, dense, nprobe=cfg["nprobe"])
    if (index.nlist, index.seed) != (cfg["nlist"], SEED):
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


def main():
    cli = argparse.ArgumentParser(description="Воспроизвести результаты на test Golden Set 2.3.0.")
    cli.add_argument("--data-dir", type=Path, default=DATA, help="Каталог данных и результатов")
    cli.add_argument("--reference", choices=("macos", "published"),
                     default="macos" if platform.system() == "Darwin" and platform.machine() == "arm64" else "published",
                     help="Эталон test-прогона")
    args = cli.parse_args()
    data_dir = args.data_dir.resolve()
    start = perf_counter()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    config = load_config()
    cfg = config["config"]
    golden = json.loads((GOLD / "manifest.json").read_text(encoding="utf-8"))
    if (golden["golden_set_version"], golden["split_seed"]) != (config["golden_set_version"], SEED):
        raise ValueError("Нужен Golden Set 2.3.0 с seed 20260605")

    folder, corpus, stages = prepare_corpus(data_dir, golden)
    if folder.name != config["corpus_id"]:
        raise ValueError("Собранный корпус не совпадает с final_config.json")

    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    indexes, caches = {}, {}
    output = data_dir / DEFAULT_OUTPUT.relative_to(DATA)
    labels = FINAL_CONFIG.parent
    macos_reference = labels / "macos" if args.reference == "macos" else None
    if macos_reference is not None:
        output = output.with_name("final_test_macos")

    with threadpool_limits(limits=1, user_api="blas"), threadpool_limits(limits=4, user_api="openmp"):
        for name, (file, tokenizer, b) in BM25_CONFIGS.items():
            indexes[name], caches[name] = load_or_build(
                folder, file, lambda path: load_bm25(path, corpus, tokenizer, b),
                lambda: BM25(tokenizer=tokenizer, k1=1.2, b=b).fit(corpus),
            )
        dense, caches["Dense"] = load_or_build(
            folder, "dense.zip", lambda path: DenseRetrieval.load(path, corpus=corpus, device="cpu"),
            lambda: DenseRetrieval(device="cpu").fit(corpus),
        )
        ivf, caches["IVF"] = load_or_build(
            folder, f'ivf/ivf_{cfg["nlist"]}_{SEED}.npz', lambda path: load_ivf(path, dense, cfg),
            lambda: IVFRetrieval(dense, cfg["nlist"], nprobe=cfg["nprobe"], seed=SEED).fit(),
        )
        run(config, Path(caches["Dense"]["path"]), output,
            models=(indexes["BM25 original"], indexes["BM25 optimized"], dense, ivf))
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
        "sentence-transformers", "tokenizers", "huggingface-hub", "safetensors",
        "scikit-learn", "scipy", "threadpoolctl",
    )
    metadata = {
        "reference": args.reference,
        "golden_set": config["golden_set_version"], "split": config["split"], "seed": SEED,
        "corpus_sha256": CORPUS_SHA256, "model": MODEL, "revision": REVISION,
        "cross_encoder": CE_MODEL, "cross_encoder_revision": CE_REVISION, "encoder_device": str(dense.device),
        "dense_build_device": dense.encoding_device, "dense_encoding_seconds": dense.encoding_seconds,
        "ivf_training_seconds": ivf.build_seconds, "elapsed_seconds": perf_counter() - start,
        "tokenizers_parallelism": os.environ["TOKENIZERS_PARALLELISM"],
        "python": platform.python_version(), "platform": platform.platform(),
        "hardware": hardware, "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(), "threadpools": pools,
        "packages": {package: version(package) for package in packages}, "stages": stages, "indexes": caches,
    }
    atomic_write(output / "final_test_environment.json", lambda file: json.dump(metadata, file, indent=2))
    finalize(labels / "final_test_judgments.jsonl", labels / "final_test_audit.jsonl",
             output, folder / "corpus.jsonl", macos_reference=macos_reference)


if __name__ == "__main__":
    main()

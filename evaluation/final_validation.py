import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

from evaluation.metrics import ranking_metrics
from parsers.utils import ROOT, atomic_write


SEED = 20260605
CUTOFF = 100
NDCG_AT = (3, 10)
SUMMARY_METRICS = (
    "nDCG@3", "nDCG@10", "AP@100", "RR@100", "Recall@10", "Recall@100",
    "Precision@10", "Judged@10", "Judged@100",
)
CORPUS_ID = "html_headers_192_32_5f65f818cd86a653"
GOLD = ROOT / "data/golden_set"
BASE_QRELS = GOLD / "qrels/html_headers_192_32.jsonl"


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        yield from map(json.loads, file)


def write_rows(path, rows):
    def write(file):
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    atomic_write(path, write)


def write_summary(path, rows):
    def write(file):
        writer = csv.DictWriter(file, fieldnames=("system", *SUMMARY_METRICS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    atomic_write(path, write)


def qrels_for(queries, path):
    qrels = defaultdict(dict)
    for row in read_rows(path):
        query_id = row["query_id"]
        if query_id in queries:
            qrels[query_id][row["chunk_id"]] = row["relevance"]
    return qrels


def load_models(index, device, *, with_ivf, nlist=1024, nprobe=32):
    import torch

    from retrieval.bm25 import BM25
    from retrieval.dense import DenseRetrieval
    from retrieval.ivf import IVFRetrieval

    torch.manual_seed(SEED)
    if device == "cpu":
        torch.set_num_threads(4)
    dense = DenseRetrieval.load(index, device=device)
    if len(dense.chunks) != 148962:
        raise ValueError("Expected the full corpus of 148,962 chunks")
    bm25 = BM25().fit(dense.chunks)
    optimized = BM25(k1=1.2, b=0.5, tokenizer="combined").fit(dense.chunks)
    ivf = IVFRetrieval(dense, nlist, nprobe=nprobe, seed=SEED).fit() if with_ivf else None
    return bm25, optimized, dense, ivf


def run(index, directory, device):
    from retrieval.hybrid import HybridRetrieval
    from retrieval.reranker import CrossEncoderReranker

    queries = {row["query_id"]: row for row in read_rows(GOLD / "queries.jsonl")
               if row["split"] == "validation"}
    assert len(queries) == 40
    qrels = qrels_for(queries, BASE_QRELS)
    bm25, optimized, dense, ivf = load_models(index, device, with_ivf=True)
    fusion = {
        "rrf10": dict(method="rrf", c=10),
        "rrf40": dict(method="rrf", c=40),
        "minmax": dict(method="convex", alpha=0.6, normalization="minmax"),
    }
    hybrids = {
        (backend, name): HybridRetrieval(optimized, retriever, depth=100, **settings)
        for backend, retriever in (("exact", dense), ("ivf", ivf))
        for name, settings in fusion.items()
    }
    rerankers = {depth: CrossEncoderReranker(None, rerank_depth=depth, batch_size=32,
                                             device=device) for depth in (10, 20)}
    chunks = {chunk["chunk_id"]: chunk for chunk in dense.chunks}
    runs = []
    pool = set()

    for position, (query_id, query) in enumerate(queries.items(), 1):
        text = query["query"]
        candidates = {backend: hybrids[backend, "minmax"].candidates(text)
                      for backend in ("exact", "ivf")}
        first = {(backend, name): hybrid.rank(candidates[backend], CUTOFF)
                 for (backend, name), hybrid in hybrids.items()}
        selected = sorted({hit["chunk"]["chunk_id"] for hits in first.values()
                           for hit in hits[:20]})
        scores, _, _ = rerankers[20].cached_scores(
            directory / "logits.sqlite3", dense.corpus_sha256, query_id, text,
            [chunks[key] for key in selected],
        )
        rankings = {
            "bm25": bm25.search(text, CUTOFF),
            "bm25_optimized": optimized.search(text, CUTOFF),
            "dense": dense.search(text, CUTOFF),
        }
        for (backend, name), hits in first.items():
            rankings[f"{backend}/{name}/0"] = hits
            for depth, reranker in rerankers.items():
                logits = [scores[hit["chunk"]["chunk_id"]][0] for hit in hits[:depth]]
                rankings[f"{backend}/{name}/{depth}"] = reranker.rerank(
                    text, hits, CUTOFF, logits=logits,
                )
        for system, hits in rankings.items():
            ids = [hit["chunk"]["chunk_id"] for hit in hits]
            assert len(ids) == len(set(ids)) == CUTOFF, (query_id, system)
            runs.append(dict(query_id=query_id, system=system, ranking=ids))
            pool.update((query_id, key) for key in ids[:10] if key not in qrels[query_id])
        print(f"{position}/{len(queries)} {query_id}", flush=True)

    write_rows(directory / "rankings.jsonl", runs)
    write_rows(directory / "pool.jsonl", (
        {
            "query_id": query_id, "query": queries[query_id]["query"],
            "intent": queries[query_id]["intent"], "chunk_id": key,
            **{name: chunks[key][name] for name in ("heading_path", "raw_text", "url")},
        }
        for query_id, key in sorted(pool)
    ))
    print(f"{len(pool)} missing top-10 judgments", flush=True)


def summarize(rankings, qrels_path):
    runs = list(read_rows(rankings))
    qrels = qrels_for({row["query_id"] for row in runs}, qrels_path)
    results = defaultdict(list)
    for row in runs:
        results[row["system"]].append(ranking_metrics(
            row["ranking"], qrels[row["query_id"]], CUTOFF, ndcg_at=NDCG_AT,
        ))
    return sorted(
        (dict(system=system, **{key: mean(row[key] for row in rows) for key in SUMMARY_METRICS})
         for system, rows in results.items()),
        key=lambda row: (-row["nDCG@10"], row["system"]),
    )


def main():
    parser = argparse.ArgumentParser(description="Compare final search candidates on validation")
    parser.add_argument("--index", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data/corpus/final_validation")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--qrels", type=Path, default=BASE_QRELS)
    args = parser.parse_args()
    if args.index is not None:
        run(args.index, args.output, args.device)
    result = summarize(args.output / "rankings.jsonl", args.qrels)
    write_rows(args.output / "summary.jsonl", result)
    write_summary(args.output / "summary.csv", result)
    for row in result:
        print(row["system"], *(f"{value:.4f}" for value in list(row.values())[1:]))


if __name__ == "__main__":
    main()

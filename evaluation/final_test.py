import argparse
from collections import defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
from statistics import mean

from evaluation.final_validation import (
    BASE_QRELS, CUTOFF, GOLD, NDCG_AT, ROOT, SEED, SUMMARY_METRICS, load_models,
    qrels_for, read_rows, write_rows, write_summary,
)
from evaluation.metrics import ranking_metrics
from parsers.utils import DATA
from retrieval.hybrid import HybridRetrieval
from retrieval.reranker import CrossEncoderReranker


CONFIG = DATA / "evaluation/final_config.json"
LOCKED_CONFIG_SHA256 = "38ac3e99801d0844e0b9e18ac36a64e4dddba5e7c26edbd9f70cd5a088f8d3e5"
LOCKED_QRELS_SHA256 = "e4dae744bb692f6dc644e095bb7931e00b45058a06ab1586602de32c0eaf4cf7"
DEFAULT_OUTPUT = DATA / "corpus/final_test"


def load_config():
    data = CONFIG.read_bytes()
    if sha256(data).hexdigest() != LOCKED_CONFIG_SHA256:
        raise ValueError("final_config.json digest differs from the frozen validation lock")
    return json.loads(data)


def build_cascade(optimized, dense, ivf, cfg):
    first_stage = dense if cfg["backend"] == "exact" else ivf
    hybrid = HybridRetrieval(optimized, first_stage, **{
        key: cfg[key] for key in ("depth", "method", "c", "alpha", "normalization") if key in cfg
    })
    return CrossEncoderReranker(hybrid, rerank_depth=cfg["rerank_depth"],
                                batch_size=cfg["ce_batch_size"], device="cpu")


def run(config, index, output, *, models=None):
    import torch

    if config != load_config():
        raise ValueError("Config differs from the frozen validation lock")
    if sha256(BASE_QRELS.read_bytes()).hexdigest() != LOCKED_QRELS_SHA256:
        raise ValueError("qrels digest differs from the frozen test evaluation contract")
    if config.get("split") != "test" or config.get("selected_on") != "validation":
        raise ValueError("Config must identify the frozen validation selection and test split")
    if config.get("seed") != SEED or config.get("cutoff") != CUTOFF:
        raise ValueError("Unexpected split seed or evaluation cutoff")
    queries = {row["query_id"]: row for row in read_rows(GOLD / "queries.jsonl")
               if row["split"] == "test"}
    if len(queries) != 60:
        raise ValueError("Expected exactly 60 test queries")
    cfg = config["config"]
    torch.set_num_threads(4)
    if models is None:
        models = load_models(index, "cpu", with_ivf=cfg["backend"] == "ivf",
                             nlist=cfg["nlist"], nprobe=cfg["nprobe"])
    bm25, optimized, dense, ivf = models
    ce = build_cascade(optimized, dense, ivf, cfg)
    alt_ce = build_cascade(optimized, dense, ivf, {**cfg, **config["ablations"]["fusion"]})
    qrels = qrels_for(set(queries), BASE_QRELS)
    systems = {
        "BM25 original": bm25,
        "BM25 optimized": optimized,
        "Dense Exact": dense,
        "Hybrid (no CE)": ce.retriever,
        "Final": ce,
        "Final (alternative fusion)": alt_ce,
    }
    rows = []
    pool = set()
    chunks = {chunk["chunk_id"]: chunk for chunk in dense.chunks}
    for query_id, query in queries.items():
        for name, retriever in systems.items():
            hits = retriever.search(query["query"], k=CUTOFF)
            ids = [hit["chunk"]["chunk_id"] for hit in hits]
            if len(ids) != CUTOFF or len(set(ids)) != CUTOFF:
                raise ValueError(f"{name} returned invalid ranking for {query_id}")
            rows.append({"query_id": query_id, "system": name, "ranking": ids})
            pool.update((query_id, cid) for cid in ids[:10] if cid not in qrels[query_id])
        print(f"Completed test query {len(rows) // len(systems)}/{len(queries)}", flush=True)
    print(f"Pooled unjudged top-10 pairs: {len(pool)}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "final_test_runs.jsonl", rows)
    write_rows(output / "final_test_pending.jsonl", (
        {"query_id": qid, "query": queries[qid]["query"], "chunk_id": cid,
         "relevance": None, "provenance": "unjudged pooled top-10; requires reading the excerpt",
         "url": chunks[cid]["url"], "heading_path": chunks[cid]["heading_path"],
         "excerpt": chunks[cid].get("raw_text", chunks[cid]["text"])}
        for qid, cid in sorted(pool)
    ))
    corpus_manifest = index.with_name("manifest.json")
    if not corpus_manifest.is_file() and index.parent.name == "reproduction":
        corpus_manifest = index.parent.parent / "manifest.json"
    with index.open("rb") as file:
        dense_sha256 = file_digest(file, "sha256").hexdigest()
    write_rows(output / "final_test_run_manifest.jsonl", [{
        "golden_set_version": config["golden_set_version"], "split": "test",
        "selected_on": "validation", "config": config,
        "config_sha256": sha256(CONFIG.read_bytes()).hexdigest(),
        "base_qrels_sha256": sha256(BASE_QRELS.read_bytes()).hexdigest(),
        "corpus_manifest_sha256": sha256(corpus_manifest.read_bytes()).hexdigest(),
        "dense_index_sha256": dense_sha256,
        "queries_sha256": sha256((GOLD / "queries.jsonl").read_bytes()).hexdigest(),
        "query_count": len(queries), "unique_unjudged_pooled_top10_pairs": len(pool),
        "unjudged_by_system": {
            name: sum(1 for row in rows if row["system"] == name
                      for cid in row["ranking"][:10] if cid not in qrels[row["query_id"]])
            for name in systems
        },
    }])
    print(f"Saved rankings for {len(queries)} queries; pooled unjudged top-10 pairs: {len(pool)}")


def paired_permutation(before, after, *, seed=SEED, iterations=200_000):
    import numpy as np

    if len(before) != len(after) or not before:
        raise ValueError("Paired samples must be non-empty and equal length")
    delta = np.asarray(after, dtype=np.float64) - np.asarray(before, dtype=np.float64)
    observed = abs(float(delta.mean()))
    rng = np.random.default_rng(seed)
    extreme = 0
    for start in range(0, iterations, 4096):
        size = min(4096, iterations - start)
        signs = rng.integers(0, 2, size=(size, len(delta))) * 2 - 1
        extreme += int((abs((signs * delta).mean(axis=1)) >= observed).sum())
    return {"delta_mean": float(delta.mean()), "p_two_sided": (extreme + 1) / (iterations + 1),
            "iterations": iterations, "seed": seed}


def finalize(extra_qrels, audit_path, output, corpus_path, *, macos_reference=None):
    queries = {row["query_id"] for row in read_rows(GOLD / "queries.jsonl") if row["split"] == "test"}
    qrels = qrels_for(queries, BASE_QRELS)
    manifest_rows = list(read_rows(output / "final_test_run_manifest.jsonl"))
    if len(manifest_rows) != 1:
        raise ValueError("Expected exactly one completed run manifest")
    manifest = manifest_rows[0]
    if (manifest["config_sha256"] != LOCKED_CONFIG_SHA256
            or manifest["base_qrels_sha256"] != LOCKED_QRELS_SHA256
            or sha256(CONFIG.read_bytes()).hexdigest() != LOCKED_CONFIG_SHA256
            or sha256(BASE_QRELS.read_bytes()).hexdigest() != LOCKED_QRELS_SHA256
            or sha256((GOLD / "queries.jsonl").read_bytes()).hexdigest() != manifest["queries_sha256"]):
        raise ValueError("Run manifest does not match the locked config and qrels")
    expected_systems = {"BM25 original", "BM25 optimized", "Dense Exact",
                        "Hybrid (no CE)", "Final", "Final (alternative fusion)"}
    rankings_path = output / "final_test_runs.jsonl"
    runs = list(read_rows(rankings_path))
    observed = {(row["query_id"], row["system"]) for row in runs}
    expected = {(qid, name) for qid in queries for name in expected_systems}
    if len(runs) != 360 or len(observed) != 360 or observed != expected:
        raise ValueError("Run must contain exactly one ranking for each of 6 systems × 60 queries")
    pool_rows = list(read_rows(output / "final_test_pending.jsonl"))
    expected_pool = {(row["query_id"], row["chunk_id"]) for row in pool_rows}
    if (len(pool_rows) != len(expected_pool)
            or len(expected_pool) != manifest["unique_unjudged_pooled_top10_pairs"]):
        raise ValueError("Pending pool does not match its run manifest")
    actual_pool = {(row["query_id"], cid) for row in runs for cid in row["ranking"][:10]
                   if cid not in qrels[row["query_id"]]}
    if actual_pool != expected_pool:
        raise ValueError("Pending pool differs from unknown query/chunk pairs in frozen rankings")
    added = defaultdict(dict)
    label_rows = list(read_rows(extra_qrels))
    if macos_reference is not None:
        reference = json.loads((macos_reference / "reference.json").read_text(encoding="utf-8"))
        removed = {tuple(pair) for pair in reference["removed_pairs"]}
        published_pairs = {(row["query_id"], row["chunk_id"]) for row in label_rows}
        if not removed <= published_pairs:
            raise ValueError("macOS exclusions must be pairs from the published test judgments")
        new_labels = list(read_rows(macos_reference / "judgments.jsonl"))
        label_rows = [row for row in label_rows if (row["query_id"], row["chunk_id"]) not in removed]
        label_rows.extend(new_labels)
    for row in label_rows:
        qid, cid, grade = row["query_id"], row["chunk_id"], row["relevance"]
        if qid not in queries or type(grade) is not int or grade not in (0, 1, 2):
            raise ValueError(f"Invalid test judgment row: {row}")
        if not row.get("reason") or not row.get("provenance"):
            raise ValueError(f"Judgment lacks reason or provenance: {qid}, {cid}")
        if cid in qrels[qid] or cid in added[qid]:
            raise ValueError(f"Duplicate/rejudged pair: {qid}, {cid}")
        added[qid][cid] = grade
    for qid, rels in added.items():
        qrels[qid].update(rels)
    added_pairs = {(qid, cid) for qid, rels in added.items() for cid in rels}
    if added_pairs != expected_pool:
        raise ValueError(
            "Separate test labels must cover exactly the exported pending pool "
            f"({len(expected_pool - added_pairs)} missing labels, "
            f"{len(added_pairs - expected_pool)} extra labels)"
        )
    audit_rows = list(read_rows(audit_path))
    if len(audit_rows) != 24 or len({(r["query_id"], r["chunk_id"]) for r in audit_rows}) != 24:
        raise ValueError("Expected the locked independent audit sample of 24 unique pairs")
    if macos_reference is not None:
        new_audit = list(read_rows(macos_reference / "audit.jsonl"))
        audit_pairs = {(row["query_id"], row["chunk_id"]) for row in new_audit}
        new_pairs = {(row["query_id"], row["chunk_id"]) for row in new_labels}
        if len(new_audit) != len(audit_pairs) or audit_pairs != new_pairs or audit_pairs & published_pairs:
            raise ValueError("Expected an independent audit for each new macOS judgment")
        audit_rows.extend(new_audit)
        with rankings_path.open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != reference["rankings_sha256"]:
                raise ValueError("Rankings differ from the frozen macOS reference")
    labels_by_key = {(row["query_id"], row["chunk_id"]): row for row in label_rows}
    audit_changes = 0
    for row in audit_rows:
        key = (row["query_id"], row["chunk_id"])
        final_grade = row["relevance"]
        if key not in expected_pool or type(final_grade) is not int or final_grade not in (0, 1, 2):
            raise ValueError(f"Invalid audit row: {row}")
        label = labels_by_key[key]
        if row.get("audit_relevance") != row["first_pass_relevance"]:
            audit_changes += 1
            label["reason"] = row["reason"]
        label["relevance"] = final_grade
        audit_note = "independent blind audit, final grade adjudicated"
        if audit_note not in label["provenance"]:
            label["provenance"] += f"; {audit_note}"
        added[key[0]][key[1]] = final_grade
        qrels[key[0]][key[1]] = final_grade
    for row in label_rows:
        row.setdefault("annotator", "Codex language-model annotation (three independent workers)")
        row.setdefault("judged_at", "2026-12-14")
        row["method"] = (
            "read query and source chunk text; 0/1/2 relevance scale; blind to system and rank; "
            "no keyword, regex, or similarity heuristic"
        )
    write_rows(output / "final_test_judgments.jsonl", sorted(
        label_rows, key=lambda row: (row["query_id"], row["chunk_id"])))
    by_system = defaultdict(list)
    for row in runs:
        unknown = set(row["ranking"][:10]) - qrels[row["query_id"]].keys()
        if unknown:
            raise ValueError(f"Missing top-10 labels for {row['query_id']}: {len(unknown)}")
        by_system[row["system"]].append({
            "query_id": row["query_id"],
            **ranking_metrics(row["ranking"], qrels[row["query_id"]], CUTOFF, ndcg_at=NDCG_AT),
        })
    summary = [{"system": system, **{key: mean(row[key] for row in rows) for key in SUMMARY_METRICS}}
               for system, rows in by_system.items()]
    write_rows(output / "final_test_metrics.jsonl", summary)
    write_summary(output / "final_test_metrics.csv", summary)
    index = {name: {row["query_id"]: row["nDCG@10"] for row in rows}
             for name, rows in by_system.items()}
    paired = paired_permutation(
        [index["BM25 original"][qid] for qid in sorted(queries)],
        [index["Final"][qid] for qid in sorted(queries)],
    )
    write_rows(output / "final_test_paired_test.jsonl", [paired])
    remaining = {
        name: sum(cid not in qrels[row["query_id"]]
                  for row in runs if row["system"] == name for cid in row["ranking"][10:100])
        for name in by_system
    }
    write_rows(output / "final_test_remaining_unknown.jsonl", [{
        "unjudged_unique_pairs_below_10_by_system": remaining,
        "interpretation": "AP@100, RR@100 and Recall@100 remain conditional on judged qrels",
    }])
    query_rows = {row["query_id"]: row for row in read_rows(GOLD / "queries.jsonl")
                  if row["split"] == "test"}
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    chunks = {row["chunk_id"]: row for row in read_rows(corpus_path)}
    loss_cases = sorted(
        ((index["Final"][qid] - index["BM25 original"][qid], qid) for qid in queries),
        key=lambda item: (item[0], item[1]),
    )[:5]
    run_by_query = {(row["query_id"], row["system"]): row["ranking"] for row in runs}
    failure_cases = list(
        {"query_id": qid, "query": query_rows[qid]["query"], "nDCG10_delta": delta,
         "reviewed_cause": None,
         "bm25_top10": [{"chunk_id": cid, "relevance": qrels[qid].get(cid),
                         "excerpt": chunks[cid].get("raw_text", chunks[cid]["text"])}
                        for cid in run_by_query[qid, "BM25 original"][:10]],
         "final_top10": [{"chunk_id": cid, "relevance": qrels[qid].get(cid),
                          "excerpt": chunks[cid].get("raw_text", chunks[cid]["text"])}
                         for cid in run_by_query[qid, "Final"][:10]]}
        for delta, qid in loss_cases
    )
    write_rows(output / "final_test_failure_cases_review.jsonl", failure_cases)
    write_rows(output / "final_test_annotation_summary.jsonl", [{
        "pooled_pairs": len(expected_pool),
        "label_distribution": {str(grade): sum(row["relevance"] == grade for row in label_rows)
                               for grade in (0, 1, 2)},
        "audit_pairs": len(audit_rows), "final_grade_changes": audit_changes,
        "unjudged_unique_pairs_below_10_by_system": remaining,
        "config_sha256": manifest["config_sha256"], "base_qrels_sha256": manifest["base_qrels_sha256"],
    }])
    print(json.dumps({"systems": summary, "paired_final_vs_original_bm25": paired}, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Evaluate the frozen search configuration on test")
    sub = parser.add_subparsers(dest="command", required=True)
    test = sub.add_parser("run")
    test.add_argument("--confirm-locked-test-config", action="store_true")
    test.add_argument("--index", type=Path, help="Dense index zip; defaults to ROOT/data/corpus/<corpus_id>/dense.zip")
    test.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    labels = sub.add_parser("finalize")
    labels.add_argument("--qrels", type=Path, required=True,
                        help="Separate adjudicated test additions; each row needs query_id, chunk_id, relevance")
    labels.add_argument("--audit", type=Path, required=True,
                        help="Independent audit/adjudication rows with query_id, chunk_id, relevance, reason")
    labels.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    labels.add_argument("--corpus", type=Path,
                        help="Corpus JSONL; defaults to ROOT/data/corpus/<corpus_id>/corpus.jsonl")
    args = parser.parse_args()
    if args.command == "run":
        if not args.confirm_locked_test_config:
            parser.error("test access is gated; confirm only after parent freezes configuration")
        config = load_config()
        index = args.index
        if index is None:
            folder = DATA / "corpus" / config["corpus_id"]
            index = folder / "reproduction/dense.zip"
            if not index.is_file():
                index = folder / "dense.zip"
        run(config, index, args.output)
    else:
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        corpus_path = args.corpus or (ROOT / "data/corpus" / config["corpus_id"] / "corpus.jsonl")
        finalize(args.qrels, args.audit, args.output, corpus_path)


if __name__ == "__main__":
    main()

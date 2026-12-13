from time import perf_counter

import pandas as pd

from evaluation.metrics import ranking_metrics


def summarize(results):
    latency = results["latency_ms"]
    scores = results.drop(columns=["query_id", "query", "latency_ms"]).mean()
    scores.index = scores.index.str.replace(r"^(AP|RR)@", r"M\1@", regex=True)
    scores["Latency mean (ms)"] = latency.mean()
    scores["Latency p50 (ms)"] = latency.quantile(0.50)
    scores["Latency p95 (ms)"] = latency.quantile(0.95)
    return scores


def evaluate(retriever, queries, qrels, k=100):
    queries = list(queries)
    if queries:
        retriever.search(queries[0]["query"], k=k)

    depth = min(k, 100)
    rows = []
    for query in queries:
        query_id = query["query_id"]
        text = query["query"]
        start = perf_counter()
        hits = retriever.search(text, k=k)
        latency = (perf_counter() - start) * 1000
        ranking = [hit["chunk"]["chunk_id"] for hit in hits[:k]]
        metrics = ranking_metrics(ranking, qrels.get(query_id, {}), depth)
        rows.append({"query_id": query_id, "query": text, **metrics, "latency_ms": latency})

    columns = ["query_id", "query", *ranking_metrics([], {}, depth), "latency_ms"]
    results = pd.DataFrame(rows, columns=columns)
    scores = pd.DataFrame([summarize(results)], index=["all"])
    return results, scores

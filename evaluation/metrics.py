from math import log2


def dcg(grades):
    return sum((2 ** grade - 1) / log2(i + 2) for i, grade in enumerate(grades))


def ranking_metrics(ranking, rels, depth=100):
    grades = [rels.get(chunk_id, 0) for chunk_id in ranking[:100]]
    ideal = dcg(sorted(rels.values(), reverse=True)[:10])
    relevant = sum(grade >= 1 for grade in rels.values())
    ranks = [i for i, grade in enumerate(grades, 1) if grade >= 1]
    top10 = sum(rank <= 10 for rank in ranks)
    top_depth = [rank for rank in ranks if rank <= depth]
    ap = sum(i / rank for i, rank in enumerate(top_depth, 1))

    return {
        "nDCG@10": dcg(grades[:10]) / ideal if ideal else 0.0,
        f"AP@{depth}": ap / relevant if relevant else 0.0,
        f"RR@{depth}": 1 / top_depth[0] if top_depth else 0.0,
        "Recall@10": top10 / relevant if relevant else 0.0,
        "Recall@100": len(ranks) / relevant if relevant else 0.0,
        "Precision@10": top10 / 10,
        "Judged@10": sum(chunk_id in rels for chunk_id in ranking[:10]) / 10,
        "Judged@100": sum(chunk_id in rels for chunk_id in ranking[:100]) / 100,
    }

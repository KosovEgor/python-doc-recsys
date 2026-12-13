from collections import defaultdict


def spans(chunks):
    docs = defaultdict(list)
    for chunk in chunks:
        docs[chunk["doc_id"]].append((chunk["start_char"], chunk["end_char"]))
    return docs


def coverage(fragments, chunks):
    docs = spans(chunks)
    for doc, intervals in docs.items():
        merged = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1]:
                left, right = merged[-1]
                merged[-1] = left, max(right, end)
            else:
                merged.append((start, end))
        docs[doc] = merged

    total = weight = full = 0
    for fragment in fragments:
        start, end = fragment["start_char"], fragment["end_char"]
        covered = sum(max(0, min(end, right) - max(start, left))
                      for left, right in docs.get(fragment["doc_id"], ()))
        gain = 2 ** fragment["relevance"] - 1
        total += gain * covered / (end - start)
        weight += gain
        full += covered == end - start
    return total / weight if weight else 0.0, full


def contained(fragments, chunks):
    docs = spans(chunks)
    return sum(any(left <= row["start_char"] and row["end_char"] <= right
                   for left, right in docs.get(row["doc_id"], ())) for row in fragments)

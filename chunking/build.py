import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from statistics import mean, median
from urllib.parse import quote

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from parsers.utils import DATA, SOURCES, atomic_write, parsed_path, select_sources, stable_id, write_jsonl

from .fixed import fixed_spans
from .html import html_spans
from .recursive import recursive_spans


MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
STRATEGIES = ("fixed", "recursive", "html", "html_headers")
LIBRARIES = {"python": "Python", "numpy": "NumPy", "pandas": "pandas",
             "sklearn": "scikit-learn", "pytorch": "PyTorch"}


@lru_cache(maxsize=1)
def get_tokenizer():
    tokenizer = Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer.json", revision=REVISION))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer


def canonical_page(document):
    parts = []
    spans = []
    start = 0
    for block in document["blocks"]:
        text = block["text"]
        end = start + len(text)
        parts.append(text)
        spans.append((start, end, block))
        start = end + 2
    return "\n\n".join(parts), spans


def header_text(document, headings, tokenizer, budget):
    if not budget:
        return ""
    names = [LIBRARIES[document["source"]], document["title"], *headings]
    seen = set()
    lines = []
    for name in names:
        key = name.strip().casefold()
        if key and key not in seen:
            seen.add(key)
            lines.append(name)
    header = "\n".join(lines)
    offsets = tokenizer.encode(header, add_special_tokens=False).offsets
    if len(offsets) <= budget:
        return header
    for _, end in reversed(offsets[:budget]):
        prefix = header[:end].rstrip()
        if len(tokenizer.encode(prefix, add_special_tokens=False).ids) <= budget:
            return prefix
    return ""


def chunk_document(document, tokenizer, strategy, chunk_size, overlap, max_header_tokens):
    text, spans = canonical_page(document)
    if strategy == "fixed":
        ranges = fixed_spans(text, tokenizer, chunk_size, overlap)
    elif strategy == "recursive":
        ranges = recursive_spans(text, tokenizer, chunk_size, overlap)
    else:
        ranges = html_spans(text, spans, tokenizer, chunk_size, overlap)
    starts = [start for start, _, _ in spans]
    ends = [end for _, end, _ in spans]
    for start, end in ranges:
        raw_text = text[start:end]
        if not raw_text.strip():
            continue
        blocks = [block for _, _, block in spans[bisect_right(ends, start):bisect_left(starts, end)]]
        first = next((block for block in blocks if block["type"] != "heading"), blocks[0])
        content = [block["type"] for block in blocks if block["type"] != "heading"]
        header = (header_text(document, first["heading_path"], tokenizer, max_header_tokens)
                  if strategy == "html_headers" else "")
        final_text = f"{header}\n\n{raw_text}" if header else raw_text
        yield {
            "chunk_id": stable_id(document["doc_id"], strategy, start, end, final_text),
            "doc_id": document["doc_id"], "source": document["source"], "version": document["version"],
            "title": document["title"], "url": document["url"] + (
                "#" + quote(first["anchor"], safe="") if first["anchor"] else ""
            ),
            "heading_path": first["heading_path"], "text": final_text, "raw_text": raw_text,
            "chunk_type": content[0] if content and len(set(content)) == 1 else "mixed" if content else "heading",
            "strategy": strategy,
            "token_count": len(tokenizer.encode(final_text, add_special_tokens=False).ids),
            "block_ids": [block["block_id"] for block in blocks], "start_char": start, "end_char": end,
        }


def percentile(sorted_values, percent):
    position = (len(sorted_values) - 1) * percent / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)


def build_corpus(sources=None, strategy="html_headers", chunk_size=192, overlap=32,
                 max_header_tokens=48, save=True, *, sample=False, data_dir=DATA):
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}")
    if not all(type(value) is int for value in (chunk_size, overlap, max_header_tokens)):
        raise ValueError("Token budgets must be integers")
    if not 0 <= overlap < chunk_size or max_header_tokens < 0:
        raise ValueError("Require 0 <= overlap < chunk_size and max_header_tokens >= 0")
    names = select_sources(sources)
    paths = {source: parsed_path(source, sample, data_dir=data_dir) for source in names}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Parse the documentation first: {path}")
    tokenizer = get_tokenizer()
    chunks = []
    versions = {source: set() for source in names}
    fingerprints = {}
    pages = 0
    for source, path in paths.items():
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for line in file:
                digest.update(line)
                if not line.strip():
                    continue
                document = json.loads(line)
                versions[source].add(document["version"])
                pages += 1
                chunks.extend(chunk_document(
                    document, tokenizer, strategy, chunk_size, overlap, max_header_tokens,
                ))
        fingerprints[source] = digest.hexdigest()
    if save:
        config = {
            "strategy": strategy, "chunk_size": chunk_size, "overlap": overlap,
            "max_header_tokens": max_header_tokens, "sample": sample,
            "sources": {source: sorted(versions[source]) for source in names},
            "parsed_sha256": fingerprints, "tokenizer": MODEL, "tokenizer_revision": REVISION,
        }
        name = f"{strategy}_{chunk_size}_{overlap}_{stable_id(config)[:16]}"
        path = data_dir / "corpus" / name / "corpus.jsonl"
        write_jsonl(path, chunks)
        lengths = sorted(chunk["token_count"] for chunk in chunks) or [0]
        manifest = {
            **config, "page_count": pages, "chunk_count": len(chunks),
            "length_tokens": {"mean": mean(lengths), "median": median(lengths), "max": lengths[-1],
                              "p90": percentile(lengths, 90), "p95": percentile(lengths, 95)},
            "chunks_by_source": dict(Counter(chunk["source"] for chunk in chunks)),
            "chunks_by_type": dict(Counter(chunk["chunk_type"] for chunk in chunks)),
            "size_bytes": path.stat().st_size,
        }
        atomic_write(path.with_name("manifest.json"), lambda file: json.dump(
            manifest, file, ensure_ascii=False, indent=2,
        ))
    return chunks


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--sources", nargs="+", choices=SOURCES)
    cli.add_argument("--strategy", choices=STRATEGIES, default="html_headers")
    cli.add_argument("--chunk-size", type=int, default=192)
    cli.add_argument("--overlap", type=int, default=32)
    cli.add_argument("--max-header-tokens", type=int, default=48)
    cli.add_argument("--sample", action="store_true")
    args = cli.parse_args()
    print(len(build_corpus(**vars(args))))

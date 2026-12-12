from itertools import groupby

from .recursive import recursive_spans


def html_spans(text, spans, tokenizer, chunk_size, overlap):
    def group_key(span):
        block = span[2]
        return block["section_id"], block["type"] == "heading"

    def count(start, end):
        return len(tokenizer.encode(text[start:end], add_special_tokens=False).ids)

    for (_, heading), group in groupby(spans, group_key):
        if heading:
            continue
        start = end = None
        for block_start, block_end, block in group:
            if start is not None and count(start, block_end) > chunk_size:
                yield start, end
                start = None
            if start is None and count(block_start, block_end) > chunk_size:
                for left, right in recursive_spans(
                    text[block_start:block_end], tokenizer, chunk_size, overlap,
                    code=block["type"] == "code",
                ):
                    yield block_start + left, block_start + right
                continue
            if start is None:
                start = block_start
            end = block_end
        if start is not None:
            yield start, end

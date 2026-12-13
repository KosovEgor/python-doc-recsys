from bisect import bisect_left, bisect_right
import re

from .fixed import token_windows


BOUNDARIES = (r"\n[ \t]*\n\s*", r"[.!?][\"'’”)]*\s+", r"\s+")


def recursive_spans(text, tokenizer, chunk_size, overlap, code=False):
    patterns = (r"\n", *BOUNDARIES) if code else BOUNDARIES
    boundaries = [[match.end() for match in re.finditer(pattern, text)] for pattern in patterns]

    def choose_end(starts, first, hard_end, previous_end):
        if hard_end == len(starts) - 1:
            return hard_end, starts[hard_end]
        for positions in boundaries:
            index = bisect_right(positions, starts[hard_end]) - 1
            if index < 0:
                continue
            candidate = bisect_left(starts, positions[index], first + 1, hard_end + 1)
            if candidate > max(first, previous_end) and positions[index] > starts[first]:
                return candidate, positions[index]
        return hard_end, starts[hard_end]

    yield from token_windows(text, tokenizer, chunk_size, overlap, choose_end)

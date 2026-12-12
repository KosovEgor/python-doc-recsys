def fixed_spans(text, tokenizer, chunk_size, overlap):
    yield from token_windows(text, tokenizer, chunk_size, overlap)


def token_windows(text, tokenizer, chunk_size, overlap, choose_end=None):
    offsets = [(start, end) for start, end in tokenizer.encode(text, add_special_tokens=False).offsets
               if start < end]
    if not offsets:
        return
    starts = [0, *(start for start, _ in offsets[1:]), len(text)]
    first = 0
    left = 0
    previous_end = 0
    while first < len(offsets):
        hard_end = min(first + chunk_size, len(offsets))
        end, right = hard_end, starts[hard_end]
        if choose_end:
            end, right = choose_end(starts, first, hard_end, previous_end)
        while end > first and len(tokenizer.encode(
            text[left:right], add_special_tokens=False
        ).ids) > chunk_size:
            end -= 1
            right = starts[end]
        if end <= first:
            raise ValueError("A token span cannot fit the requested chunk_size")
        if end > previous_end and left < right:
            yield left, right
            previous_end = end
        if end == len(offsets):
            break
        first = max(first + 1, end - overlap)
        left = right if first == end else starts[first]

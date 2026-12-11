"""Recursive character splitting (paragraph -> line -> sentence -> word). Owner: Member 2.

Idea: keep text together at the largest natural boundary that fits.
  1. If a span fits in the size limit, it is one chunk.
  2. Otherwise cut it at paragraph breaks and pack neighbouring paragraphs
     together while they still fit.
  3. A single paragraph that is still too long is cut again at line breaks,
     then at sentence ends, then at word boundaries.

Guarantees (checked in tests/test_recursive.py):
  * chunk.text == doc[chunk.start:chunk.end]   (offsets are exact, nothing is rewritten)
  * every chunk has at most `size` tokens, including its overlap
  * every non-whitespace character of the document is in at least one chunk
  * chunks come out in document order

Token counting: `size` and `overlap` are in tokens. The default counter counts
whitespace-separated words, so it needs no model download. Pass `length_fn` to
count with a real tokenizer instead. All chunkers in an experiment must use the
same counter, or "size 256" means something different for each strategy.
"""
import re
from typing import Callable

from .base import Chunk

# Coarsest boundary first. Each separator stays attached to the piece before it,
# so the pieces always tile the span exactly and offsets never drift.
SEPARATORS: list[tuple[str, re.Pattern]] = [
    ("paragraph", re.compile(r"\n[ \t]*\n\s*")),
    ("line", re.compile(r"\n")),
    ("sentence", re.compile(r"(?<=[.!?])\s+")),
    ("word", re.compile(r"\s+")),
]

_WORD = re.compile(r"\S+")

Span = tuple[int, int]


def count_tokens(text: str) -> int:
    """Default token counter: number of whitespace-separated words."""
    return len(_WORD.findall(text))


def _pieces(doc: str, start: int, end: int, pattern: re.Pattern) -> list[Span]:
    """Cut doc[start:end] after every separator match. Pieces tile the span exactly."""
    spans, prev = [], start
    for m in pattern.finditer(doc, start, end):
        cut = m.end()
        if prev < cut < end:
            spans.append((prev, cut))
            prev = cut
    spans.append((prev, end))
    return spans


def _hard_split(doc: str, start: int, end: int, limit: int, length_fn: Callable[[str], int]) -> list[Span]:
    """Last resort for one unbroken string longer than the limit: halve it by characters."""
    if end - start <= 1 or length_fn(doc[start:end]) <= limit:
        return [(start, end)]
    mid = (start + end) // 2
    return _hard_split(doc, start, mid, limit, length_fn) + _hard_split(doc, mid, end, limit, length_fn)


def _split(doc: str, start: int, end: int, level: int, limit: int, length_fn: Callable[[str], int]) -> list[Span]:
    """Return spans covering doc[start:end], each at most `limit` tokens."""
    if length_fn(doc[start:end]) <= limit:
        return [(start, end)]
    if level == len(SEPARATORS):
        return _hard_split(doc, start, end, limit, length_fn)

    pieces = _pieces(doc, start, end, SEPARATORS[level][1])
    if len(pieces) == 1:  # this separator does not occur here, try the next finer one
        return _split(doc, start, end, level + 1, limit, length_fn)

    out: list[Span] = []
    buf: Span | None = None  # neighbouring small pieces being packed together
    buf_len = 0
    for s, e in pieces:
        n = length_fn(doc[s:e])
        if n > limit:
            # Too long on its own: close the buffer, then cut this piece more finely.
            if buf is not None:
                out.append(buf)
                buf, buf_len = None, 0
            out.extend(_split(doc, s, e, level + 1, limit, length_fn))
            continue
        if buf is not None and buf_len + n > limit:
            out.append(buf)
            buf, buf_len = None, 0
        buf = (s, e) if buf is None else (buf[0], e)
        buf_len += n
    if buf is not None:
        out.append(buf)
    return out


def _trim(doc: str, start: int, end: int) -> Span:
    """Drop leading and trailing whitespace from a span, keeping offsets exact."""
    while start < end and doc[start].isspace():
        start += 1
    while end > start and doc[end - 1].isspace():
        end -= 1
    return start, end


def _extend_back(doc: str, floor: int, start: int, overlap: int, length_fn: Callable[[str], int]) -> int:
    """Move `start` back over whole words, taking at most `overlap` tokens.

    Stops after `floor` (the previous chunk's own start), so a chunk never swallows
    the whole of a short previous chunk and chunk starts stay strictly increasing.
    """
    new_start = start
    for m in reversed(list(_WORD.finditer(doc, floor, start))):
        if m.start() <= floor or length_fn(doc[m.start():start]) > overlap:
            break
        new_start = m.start()
    return new_start


def chunk(
    doc: str,
    size: int = 256,
    overlap: int = 0,
    *,
    length_fn: Callable[[str], int] | None = None,
) -> list[Chunk]:
    """Split `doc` into chunks of at most `size` tokens.

    With overlap > 0, each chunk after the first also starts with up to `overlap`
    tokens from the end of the previous chunk. The overlap is counted inside
    `size`, so the new text per chunk is at most `size - overlap` tokens.
    `meta["core_start"]` is where the chunk's new (non-overlap) text begins.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must satisfy 0 <= overlap < size")
    length_fn = length_fn or count_tokens

    cores = [_trim(doc, s, e) for s, e in _split(doc, 0, len(doc), 0, size - overlap, length_fn)]
    cores = [(s, e) for s, e in cores if s < e]

    chunks: list[Chunk] = []
    for i, (core_start, end) in enumerate(cores):
        start = core_start
        if overlap and i > 0:
            start = _extend_back(doc, cores[i - 1][0], core_start, overlap, length_fn)
        text = doc[start:end]
        chunks.append(
            Chunk(
                text=text,
                start=start,
                end=end,
                meta={
                    "strategy": "recursive",
                    "index": i,
                    "core_start": core_start,
                    "n_tokens": length_fn(text),
                },
            )
        )
    return chunks

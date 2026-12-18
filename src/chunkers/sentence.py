"""Sentence-based chunking: pack whole sentences until the size limit. Owner: Guneet (Member 2).

Unlike the fixed chunker, a chunk never starts or ends in the middle of a sentence
(unless one sentence alone is longer than `size`; that sentence is cut at word
boundaries). With overlap > 0, a chunk also starts with the last whole sentences
of the previous chunk, up to `overlap` words. The overlap is counted inside `size`.

Guarantees (tests/test_sentence_semantic.py): doc[c.start:c.end] == c.text, at most
`size` words per chunk, every non-whitespace character is in some chunk, chunks in
document order.
"""
from .base import Chunk
from .recursive import SEPARATORS, _split, _trim
from .sentences import Span, count_words, sentence_spans

_WORD_LEVEL = len(SEPARATORS) - 1   # the "word" separator of the recursive chunker


def split_long(doc: str, span: Span, limit: int) -> list[Span]:
    """Cut one sentence that is longer than the limit at word boundaries."""
    pieces = [_trim(doc, s, e) for s, e in _split(doc, span[0], span[1], _WORD_LEVEL, limit, count_words)]
    return [(s, e) for s, e in pieces if s < e]


def build_chunks(doc: str, groups: list[list[Span]], overlap: int, strategy: str) -> list[Chunk]:
    """Turn groups of sentence spans into Chunks, adding sentence-level overlap."""
    chunks: list[Chunk] = []
    for i, group in enumerate(groups):
        core_start, end = group[0][0], group[-1][1]
        start = core_start
        if overlap and i > 0:
            for s, _ in reversed(groups[i - 1][1:]):   # [1:] keeps chunk starts strictly increasing
                if count_words(doc[s:core_start]) > overlap:
                    break
                start = s
        chunks.append(Chunk(doc[start:end], start, end, {
            "strategy": strategy, "index": i, "core_start": core_start,
            "n_sentences": len(group), "n_words": count_words(doc[start:end]),
        }))
    return chunks


def chunk(doc: str, size: int = 256, overlap: int = 0) -> list[Chunk]:
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must satisfy 0 <= overlap < size")
    limit = size - overlap

    groups: list[list[Span]] = []
    current: list[Span] = []
    for span in sentence_spans(doc):
        n = count_words(doc[span[0]:span[1]])
        if n > limit:                                  # one sentence longer than a chunk
            if current:
                groups.append(current)
                current = []
            groups.extend([piece] for piece in split_long(doc, span, limit))
            continue
        if current and count_words(doc[current[0][0]:span[1]]) > limit:
            groups.append(current)
            current = []
        current.append(span)
    if current:
        groups.append(current)
    return build_chunks(doc, groups, overlap, "sentence")

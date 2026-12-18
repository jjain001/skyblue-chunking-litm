"""Semantic chunking: cut where neighbouring sentences change topic. Owner: Guneet (Member 2).

  1. Split the document into sentences (sentences.py).
  2. Embed every sentence with the retrieval model (bge-small) and take the cosine
     similarity of each sentence with the next one.
  3. Cut between two sentences when their similarity is in the lowest
     `cut_percentile` percent of this document's similarities (a topic change),
     but only once the current chunk has at least `size // 4` words, so one odd
     sentence does not become a chunk of its own.
  4. `size` is a maximum: a chunk is also closed when the next sentence would not fit.

So chunks are at most `size` words but usually shorter, and their length varies with
the text. Compare strategies with mean chunk length in mind (E2b reports it).
Overlap works as in the sentence chunker: whole sentences, counted inside `size`.

`embed_fn(list[str]) -> array of unit vectors` can be passed in (tests use a fake
one); by default the shared embedder in retrieval.py is used, so no second model is
loaded. Sentence embeddings are cached per document, so the size sweep embeds each
paper once.
"""
import numpy as np

from .base import Chunk
from .sentence import build_chunks, split_long
from .sentences import Span, count_words, sentence_spans

_cache: dict = {}   # (document hash, embed function) -> similarity of each sentence with the next


def _default_embed(texts):
    from retrieval import embedder   # imported here: loads the embedding model
    return embedder.encode(texts, normalize_embeddings=True, batch_size=128)


def _similarities(doc: str, spans: list[Span], embed_fn) -> np.ndarray:
    key = (hash(doc), len(doc), embed_fn)
    if key not in _cache:
        vecs = np.asarray(embed_fn([doc[s:e] for s, e in spans]), dtype="float32")
        _cache[key] = (vecs[:-1] * vecs[1:]).sum(axis=1)
    return _cache[key]


def chunk(doc: str, size: int = 256, overlap: int = 0, *, embed_fn=None, cut_percentile: float = 25.0) -> list[Chunk]:
    """`size` acts as a maximum chunk length; boundaries come from embedding similarity."""
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must satisfy 0 <= overlap < size")
    limit = size - overlap
    min_words = limit // 4

    spans = sentence_spans(doc)
    if not spans:
        return []
    if len(spans) > 1:
        sims = _similarities(doc, spans, embed_fn or _default_embed)
        threshold = np.percentile(sims, cut_percentile)
    else:
        sims, threshold = np.zeros(0), 0.0

    groups: list[list[Span]] = []
    current: list[Span] = []
    for i, span in enumerate(spans):
        n = count_words(doc[span[0]:span[1]])
        if n > limit:                                  # one sentence longer than a chunk
            if current:
                groups.append(current)
                current = []
            groups.extend([piece] for piece in split_long(doc, span, limit))
            continue
        if current:
            words = count_words(doc[current[0][0]:current[-1][1]])
            topic_change = sims[i - 1] < threshold and words >= min_words
            if topic_change or count_words(doc[current[0][0]:span[1]]) > limit:
                groups.append(current)
                current = []
        current.append(span)
    if current:
        groups.append(current)
    return build_chunks(doc, groups, overlap, "semantic")

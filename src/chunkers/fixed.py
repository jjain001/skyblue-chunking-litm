"""Fixed-size chunking by word count, with optional overlap."""
import re
from .base import Chunk


def chunk(doc, size=256, overlap=0):
    assert 0 <= overlap < size, "overlap must be smaller than size"
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", doc)]
    if not words:
        return []
    chunks, step = [], size - overlap
    for i in range(0, len(words), step):
        window = words[i:i + size]
        start, end = window[0][0], window[-1][1]
        chunks.append(Chunk(doc[start:end], start, end, {"idx": len(chunks)}))
        if i + size >= len(words):
            break
    return chunks

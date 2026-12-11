"""Semantic chunking: cut where neighbouring-sentence similarity drops. Owner: Member 2."""
from .base import Chunk


def chunk(doc: str, size: int = 256, overlap: int = 0) -> list[Chunk]:
    """`size` acts as a maximum chunk length; boundaries come from embedding similarity."""
    raise NotImplementedError

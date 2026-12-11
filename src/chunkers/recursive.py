"""Recursive character splitting (paragraph -> line -> sentence -> word). Owner: Member 2."""
from .base import Chunk


def chunk(doc: str, size: int = 256, overlap: int = 0) -> list[Chunk]:
    raise NotImplementedError

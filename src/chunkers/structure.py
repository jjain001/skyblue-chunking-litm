"""Structure-aware chunking: split on section headings, keep heading path in meta. Owner: Member 4."""
from .base import Chunk


def chunk(doc: str, size: int = 256, overlap: int = 0) -> list[Chunk]:
    raise NotImplementedError

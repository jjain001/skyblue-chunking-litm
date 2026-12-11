"""Parent-child chunking: small child chunks for matching, larger parents returned. Owner: Member 3."""
from .base import Chunk


def chunk(doc: str, size: int = 256, overlap: int = 0) -> list[Chunk]:
    """Return child chunks; each child's meta holds its parent's id and text."""
    raise NotImplementedError

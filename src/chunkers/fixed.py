"""Fixed-size chunking (with optional overlap). Owner: Jayesh."""
from .base import Chunk


def chunk(doc: str, size: int = 256, overlap: int = 0) -> list[Chunk]:
    """Split doc every `size` tokens; neighbouring chunks share `overlap` tokens."""
    raise NotImplementedError

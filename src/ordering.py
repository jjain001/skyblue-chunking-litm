"""Position-aware fixes for E3 (our contribution). Owner: Member 3."""
from chunkers.base import Chunk


def edge_order(ranked: list[Chunk]) -> list[Chunk]:
    """Place the strongest chunks first and last, the weakest in the middle."""
    raise NotImplementedError


def expand_to_parents(ranked: list[Chunk]) -> list[Chunk]:
    """Replace child chunks with their parents (fewer, larger chunks)."""
    raise NotImplementedError


def query_both_ends(question: str, context: str) -> str:
    """Put the question before and after the context."""
    raise NotImplementedError

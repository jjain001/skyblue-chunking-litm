"""Position-aware fixes for E3 (our contribution). Owner: Member 3."""
from chunkers.base import Chunk


def edge_order(ranked: list[Chunk]) -> list[Chunk]:
    """Place the strongest chunks first and last, the weakest in the middle."""
    front, back = [], []
    for i, c in enumerate(ranked):   # ranked is best-first, so i = 0 is the best chunk
        if i % 2 == 0:
            front.append(c)          # ranks 1, 3, 5, ... fill from the start
        else:
            back.append(c)           # ranks 2, 4, 6, ... fill from the end
    return front + back[::-1]        # reverse back so that rank 2 comes last


def expand_to_parents(ranked: list[Chunk]) -> list[Chunk]:
    """Replace child chunks with their parents (fewer, larger chunks)."""
    raise NotImplementedError


def query_both_ends(question: str, context: str) -> str:
    """Put the question before the context; generate() already adds it after."""
    return f"Question: {question}\n\n{context}"

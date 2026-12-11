"""Build the prompt context: fill a token budget and place the evidence chunk at a given position. Owner: Jayesh."""
from chunkers.base import Chunk


def build_context(chunks: list[Chunk], evidence_idx: int, position: int, budget: int = 2000) -> str:
    """Return the context string with chunks[evidence_idx] at slot `position` and distractors elsewhere,
    keeping the total length within `budget` tokens."""
    raise NotImplementedError

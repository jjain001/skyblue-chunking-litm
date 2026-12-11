"""Shared chunk type. Every chunker returns a list of these."""
from dataclasses import dataclass, field


@dataclass
class Chunk:
    text: str
    start: int            # character offset in the source document
    end: int              # character offset (exclusive)
    meta: dict = field(default_factory=dict)  # e.g. section heading, parent id, doc id

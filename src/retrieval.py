"""Dense retrieval: embed chunks, index with FAISS, return top-k. Owner: Jayesh."""
from chunkers.base import Chunk

EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def retrieve(query: str, chunks: list[Chunk], k: int = 10) -> list[tuple[Chunk, float]]:
    raise NotImplementedError

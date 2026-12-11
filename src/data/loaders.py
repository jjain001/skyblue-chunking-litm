"""Dataset loaders. Owner: Member 4.

Each loader returns a list of dicts with at least:
    {"id", "question", "answers": list[str], "document" or "passages", "evidence"}
and uses a fixed random seed so every experiment sees the same questions.
"""

SEED = 42


def load_litm_nq(num_docs: int = 20, gold_position: int = 0, n: int | None = None) -> list[dict]:
    """Lost in the Middle NQ-Open multi-document QA (github.com/nelson-liu/lost-in-the-middle)."""
    raise NotImplementedError


def load_qasper(split: str = "validation", n: int | None = None) -> list[dict]:
    raise NotImplementedError


def load_multihop_rag(n: int | None = None) -> list[dict]:
    raise NotImplementedError

"""Evaluation metrics. Owner: Member 4."""


def score(answer: str, gold_answers: list[str]) -> dict:
    """Return {"acc": 1 if any gold answer appears in the output (as in Lost in the Middle), "f1": token F1}."""
    raise NotImplementedError


def position_gap(acc_by_position: dict[int, float]) -> float:
    """Best minus worst accuracy across positions."""
    raise NotImplementedError


def recall_at_k(retrieved_ids: list, gold_ids: list, k: int) -> float:
    raise NotImplementedError

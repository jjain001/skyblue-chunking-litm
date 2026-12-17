"""Evaluation metrics. Owner: Harsh (Member 4).

score()        accuracy as in Lost in the Middle + SQuAD-style token F1
position_gap() best minus worst score across evidence positions
recall_at_k()  share of gold items found in the top-k retrieved items
"""
import re
import string
from collections import Counter


def normalize_answer(text: str) -> str:
    """SQuAD normalisation (also used by Lost in the Middle): lowercase,
    drop punctuation and the articles a/an/the, collapse whitespace."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def _f1(pred_tokens: list[str], gold_tokens: list[str]) -> float:
    common = Counter(pred_tokens) & Counter(gold_tokens)   # tokens shared, with counts
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / len(pred_tokens)
    recall = same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def score(answer: str, gold_answers: list[str]) -> dict:
    """Return {"acc": 0/1, "f1": 0..1} against the best-matching gold answer.

    acc: 1 if any gold answer appears in the model output, as in Lost in the
         Middle. We match whole words (" no " is not found inside "not"), which
         matters for QASPER's yes/no answers.
    f1:  token-overlap F1, the standard QASPER/SQuAD metric; the max over golds.
    """
    pred = normalize_answer(answer)
    golds = [g for g in (normalize_answer(g) for g in gold_answers) if g]  # empty gold would match anything
    if not golds:
        return {"acc": 0, "f1": 0.0}

    acc = int(any(f" {g} " in f" {pred} " for g in golds))
    f1 = max(_f1(pred.split(), g.split()) for g in golds)
    return {"acc": acc, "f1": round(f1, 4)}


def position_gap(acc_by_position: dict) -> float:
    """Best minus worst score across positions, e.g. {"start": .6, "middle": .4, "end": .55} -> 0.2.
    The size of the "lost in the middle" drop; 0 means position does not matter."""
    if not acc_by_position:
        return 0.0
    values = list(acc_by_position.values())
    return round(max(values) - min(values), 4)


def recall_at_k(retrieved_ids: list, gold_ids: list, k: int) -> float:
    """Fraction of gold ids that appear among the first k retrieved ids (duplicates counted once).
    Returns 0.0 when there are no gold ids, so callers should drop such questions first."""
    gold = set(gold_ids)
    if not gold:
        return 0.0
    return len(gold & set(retrieved_ids[:k])) / len(gold)

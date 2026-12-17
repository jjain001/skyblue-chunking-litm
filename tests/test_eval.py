import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from eval import normalize_answer, position_gap, recall_at_k, score


def test_normalize():
    assert normalize_answer("The  BERT-base model!") == "bertbase model"


def test_acc_substring_like_litm():
    assert score("I think the answer is Paris, France.", ["Paris"])["acc"] == 1
    assert score("London", ["Paris"])["acc"] == 0


def test_acc_any_gold():
    assert score("They use BLEU.", ["ROUGE", "BLEU"])["acc"] == 1


def test_acc_whole_words_only():
    # "no" must not match inside "not" / "know"
    assert score("It is not stated, I know.", ["No"])["acc"] == 0
    assert score("No, they do not.", ["No"])["acc"] == 1


def test_f1_exact_and_partial():
    assert score("Paris", ["Paris"])["f1"] == 1.0
    # pred "paris france" vs gold "paris": precision 1/2, recall 1 -> F1 2/3
    assert abs(score("Paris France", ["Paris"])["f1"] - 0.6667) < 1e-3
    assert score("London", ["Paris"])["f1"] == 0.0


def test_f1_takes_best_gold():
    assert score("BLEU", ["ROUGE score", "BLEU"])["f1"] == 1.0


def test_empty_gold_never_matches():
    assert score("anything", [""]) == {"acc": 0, "f1": 0.0}
    assert score("anything", ["the"]) == {"acc": 0, "f1": 0.0}  # normalises to empty


def test_position_gap():
    assert position_gap({"start": 0.6, "middle": 0.4, "end": 0.55}) == 0.2
    assert position_gap({}) == 0.0


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], ["a", "c"], k=2) == 0.5
    assert recall_at_k(["a", "b", "c"], ["a", "c"], k=3) == 1.0
    assert recall_at_k(["a", "a", "b"], ["a"], k=1) == 1.0
    assert recall_at_k(["a"], [], k=5) == 0.0

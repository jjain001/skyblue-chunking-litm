import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data.loaders import _paper_to_document, _qasper_answers, load_qasper

FAKE_PAPER = {
    "title": "A Paper ",
    "abstract": "We study things.",
    "full_text": [
        {"section_name": "Introduction", "paragraphs": ["First para.", "  ", "Second para."]},
        {"section_name": None, "paragraphs": ["Orphan para."]},
    ],
}


def _ann(spans=(), free="", yes_no=None):
    return {"extractive_spans": list(spans), "free_form_answer": free, "yes_no": yes_no}


def test_document_format():
    doc = _paper_to_document(FAKE_PAPER)
    assert doc == ("# A Paper\n\n## Abstract\n\nWe study things.\n\n## Introduction\n\n"
                   "First para.\n\nSecond para.\n\n## \n\nOrphan para.")


def test_answers_official_strings_then_single_spans():
    answers, kind = _qasper_answers([_ann(spans=["BLEU", "ROUGE"]), _ann(free="BLEU score")])
    assert answers == ["BLEU, ROUGE", "BLEU score", "BLEU", "ROUGE"]
    assert kind == "extractive"


def test_answers_yes_no():
    assert _qasper_answers([_ann(yes_no=False)]) == (["No"], "yes_no")
    assert _qasper_answers([]) == ([], "none")


# ---- real data (downloads ~11 MB once into data_cache/)

def test_qasper_real_data():
    items = load_qasper("validation", 100)
    assert len(items) == 100
    assert len({x["id"] for x in items}) == 100
    for x in items:
        assert x["question"] and x["answers"] and x["evidence"]
        assert len(x["evidence"]) == len(x["evidence_spans"])
        for para, (s, e) in zip(x["evidence"], x["evidence_spans"]):
            assert x["document"][s:e] == para      # offsets point at the exact text


def test_qasper_sample_is_fixed_and_nested():
    a10 = [x["id"] for x in load_qasper("validation", 10)]
    a100 = [x["id"] for x in load_qasper("validation", 100)]
    assert a10 == a100[:10]                         # the 10-question test is part of the full run
    assert a10 == [x["id"] for x in load_qasper("validation", 10)]


def test_multihop_real_data():
    from data.loaders import load_multihop_corpus, load_multihop_rag
    bodies = {a["id"]: a["body"] for a in load_multihop_corpus()}
    assert len(bodies) == 609
    items = load_multihop_rag()
    assert len(items) == 2255                       # 2,556 minus 301 null queries
    for x in items:
        assert x["answers"] and x["evidence"]
        for fact, (url, s, e) in zip(x["evidence"], x["evidence_spans"]):
            assert bodies[url][s:e] == fact
    assert [x["id"] for x in load_multihop_rag(10)] == [x["id"] for x in load_multihop_rag(50)][:10]

"""demo.py end to end without downloads: a fake retriever and a fake generate() stand in for the models."""
import os
import sys
import types

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
import demo  # noqa: E402


def _example():
    paras = [f"Paragraph {i} talks about topic {i}. " + " ".join(f"word{i}_{j}" for j in range(120)) + "."
             for i in range(30)]
    paras[17] = "The model reaches an F1 of 55.7 on the test set. " + paras[17]
    doc = "\n\n".join(paras)
    start = doc.index("The model reaches")
    return {"id": "q0", "paper_id": "p0", "title": "A paper", "question": "What F1 does the model reach?",
            "answers": ["55.7"], "answer_type": "extractive", "document": doc,
            "evidence": [paras[17]], "evidence_spans": [(start, start + len(paras[17]))]}


def test_demo_runs_all_three_positions(monkeypatch):
    fake = types.ModuleType("retrieval")
    fake.retrieve = lambda q, chunks, k=10: [(c, 1.0) for c in chunks[:k]]
    monkeypatch.setitem(sys.modules, "retrieval", fake)
    seen = []

    def fake_generate(question, context, max_new_tokens):
        seen.append(context)
        return "It reaches an F1 of 55.7."

    rows = demo.run(_example(), chunker="sentence", size=200, budget=2000, generate_fn=fake_generate, show=lambda *_: None)
    assert [r["position"] for r in rows] == ["start", "middle", "end"]
    assert all(r["acc"] == 1 for r in rows)
    first, mid, last = (r["evidence_doc"] for r in rows)
    n = int(first.split("/")[1])
    assert first == f"1/{n}" and last == f"{n}/{n}" and 1 < int(mid.split("/")[0]) < n
    assert len({c.split("Document [1] ")[1][:40] for c in seen}) >= 2   # different first document per position


def test_demo_without_model(monkeypatch):
    fake = types.ModuleType("retrieval")
    fake.retrieve = lambda q, chunks, k=10: [(c, 1.0) for c in chunks[:k]]
    monkeypatch.setitem(sys.modules, "retrieval", fake)
    rows = demo.run(_example(), chunker="fixed", generate_fn=None, show=lambda *_: None)
    assert len(rows) == 3 and all(r["acc"] is None for r in rows)

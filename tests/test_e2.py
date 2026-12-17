"""E2 pipeline checks without the LLM: a fake generate() stands in for Qwen."""
import os
import sys
from functools import partial

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
import e2_chunk_position as e2
from chunkers import fixed
from data.loaders import load_qasper


def test_prepare_puts_evidence_first_and_keeps_it_out_of_distractors():
    for ex in load_qasper("validation", 5):
        chunks, info = e2.prepare(ex, fixed.chunk, size=200)
        first = ex["evidence_spans"][0]
        assert e2._overlap((chunks[0].start, chunks[0].end), first) > 0
        for c in chunks[1:]:
            assert not any(e2._overlap((c.start, c.end), s) for s in ex["evidence_spans"])
        assert 0 < info["evidence_coverage"] <= 1


def test_run_writes_all_settings_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(e2, "CHUNKERS", {"fixed": fixed.chunk,
                                         "fixed_overlap": partial(fixed.chunk, overlap=50)})
    calls = []

    def fake_generate(question, context, max_new_tokens):
        calls.append(context)
        return "yes"

    out = str(tmp_path / "e2.csv")
    df = e2.run(n=3, out=out, generate_fn=fake_generate)
    assert len(df) == 3 * 2 * 3                          # questions x strategies x positions
    assert set(df["overlap"]) == {0, 50}
    assert all(w <= 2000 for w in df["context_words"])   # budget is in tokens, so fewer words

    e2.run(n=3, out=out, generate_fn=fake_generate)       # re-run: everything already done
    assert len(calls) == 18

    table = e2.summarize(df)
    assert list(table.columns) == ["start", "middle", "end", "gap"]

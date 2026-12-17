"""E2: chunking strategy x chunk size x evidence position. Owner: Harsh (Member 4).
Output: results/e2_<dataset>.csv with columns: id, strategy, size, overlap, position, answer, acc, f1
(plus paper_id, n_chunks, evidence_coverage, context_words for analysis).

For every QASPER question and every chunker:
  1. Chunk the paper.
  2. Evidence chunk = the chunk that overlaps the first gold evidence paragraph most.
  3. Distractors = every chunk that touches no evidence paragraph, ranked by
     retrieval against the question (most relevant first), so the evidence
     appears only where we put it.
  4. build_context fills ~`budget` tokens and puts the evidence chunk at the
     start / middle / end. The other chunks are the same in all three positions.
  5. Qwen2.5-3B answers (greedy, 64 new tokens); eval.score gives acc and F1.

Same questions (seed 42), size, budget and model for every strategy, so the
position gap of each chunker can be compared directly.
Saves after each (strategy, size, position) and skips finished ones on a re-run.

Usage from a notebook:
    import e2_chunk_position as e2
    e2.run(n=10, out="results/e2_qasper_test.csv")         # quick check
    e2.run(n=100)                                           # full run
    e2.CHUNKERS = {"semantic": semantic.chunk}; e2.run()   # one chunker only
"""
import os
import sys
from functools import partial

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from chunkers import fixed, recursive, semantic, structure   # noqa: E402
from context_builder import build_context                    # noqa: E402
from data.loaders import load_qasper                         # noqa: E402
from eval import position_gap, score                         # noqa: E402

POSITIONS = ["start", "middle", "end"]
MAX_NEW_TOKENS = 64

# name -> chunk function. functools.partial fixes extra settings: "fixed_overlap"
# is the fixed chunker with 50 words of overlap. Chunkers that are not merged
# yet raise NotImplementedError and are skipped with a message, so this list can
# name all of them now. Add the sentence-based variant here when it lands.
CHUNKERS = {
    "fixed": fixed.chunk,
    "fixed_overlap": partial(fixed.chunk, overlap=50),
    "recursive": recursive.chunk,
    "semantic": semantic.chunk,
    "structure": structure.chunk,
}


def _overlap(a: tuple, b: tuple) -> int:
    """Characters shared by two (start, end) spans."""
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def prepare(ex: dict, chunk_fn, size: int):
    """Chunk one paper and order its chunks for build_context.

    Returns (chunks, info): chunks[0] is the evidence chunk, then the
    distractors in retrieval order; None if no chunk covers the evidence."""
    from retrieval import retrieve          # imported here: loads the embedding model

    chunks = chunk_fn(ex["document"], size=size)
    first = ex["evidence_spans"][0]
    overlaps = [_overlap((c.start, c.end), first) for c in chunks]
    if not chunks or max(overlaps) == 0:
        return None, {}
    ev_idx = overlaps.index(max(overlaps))

    # drop every chunk that holds any evidence, not only the chosen one:
    # otherwise retrieval would rank those first and evidence would leak into the start
    distractors = [c for i, c in enumerate(chunks)
                   if i != ev_idx and not any(_overlap((c.start, c.end), s) for s in ex["evidence_spans"])]
    ranked = [c for c, _ in retrieve(ex["question"], distractors, k=len(distractors))]

    info = {
        "n_chunks": len(chunks),
        # share of the evidence paragraph inside the evidence chunk: small chunks or
        # badly placed cuts split the evidence, which is itself a chunking effect
        "evidence_coverage": round(max(overlaps) / (first[1] - first[0]), 3),
    }
    return [chunks[ev_idx]] + ranked, info


def run(n=100, size=200, budget=2000, out="results/e2_qasper.csv", generate_fn=None):
    """Run every chunker in CHUNKERS x every position on n QASPER questions."""
    if generate_fn is None:
        from generator import generate as generate_fn   # loads Qwen on the GPU only when needed

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    questions = load_qasper("validation", n)
    ids = {ex["id"] for ex in questions}

    for name, chunk_fn in CHUNKERS.items():
        overlap = getattr(chunk_fn, "keywords", {}).get("overlap", 0)   # set by partial(), else 0
        todo = [p for p in POSITIONS
                if not ids <= {r["id"] for r in rows
                               if r["strategy"] == name and r["size"] == size and r["position"] == p}]
        if not todo:
            print(f"{name} size={size}: already done", flush=True)
            continue

        try:   # chunk every paper once; the three positions reuse it
            prepared = [(ex, *prepare(ex, chunk_fn, size)) for ex in questions]
        except NotImplementedError:
            print(f"{name}: not implemented yet, skipped", flush=True)
            continue
        skipped = sum(chunks is None for _, chunks, _ in prepared)
        if skipped:
            print(f"{name}: {skipped} questions with no evidence chunk, skipped", flush=True)

        for position in todo:
            rows = [r for r in rows   # drop a half-finished earlier attempt of this setting
                    if not (r["strategy"] == name and r["size"] == size and r["position"] == position)]
            for j, (ex, chunks, info) in enumerate(prepared):
                if chunks is None:
                    continue
                context = build_context(chunks, 0, position, budget)
                answer = generate_fn(ex["question"], context, max_new_tokens=MAX_NEW_TOKENS)
                rows.append({
                    "id": ex["id"], "strategy": name, "size": size, "overlap": overlap,
                    "position": position, "answer": answer, **score(answer, ex["answers"]),
                    "paper_id": ex["paper_id"], **info, "context_words": len(context.split()),
                })
                if j % 25 == 0:
                    print(f"  {name} {position}: {j}/{len(prepared)}", flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)   # save after every position
            done = [r["f1"] for r in rows if r["strategy"] == name and r["size"] == size and r["position"] == position]
            print(f"{name} {position}: f1={sum(done) / max(len(done), 1):.3f}", flush=True)

    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, metric: str = "f1") -> pd.DataFrame:
    """Mean metric per strategy x position, plus the gap (best minus worst position)."""
    table = df.pivot_table(index=["strategy", "size"], columns="position", values=metric, aggfunc="mean")
    table = table[[p for p in POSITIONS if p in table.columns]]
    table["gap"] = [position_gap(row.dropna().to_dict()) for _, row in table.iterrows()]
    return table.round(3)


if __name__ == "__main__":
    df = run(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
    print(summarize(df))

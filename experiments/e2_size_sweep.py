"""Chunk-size sweep: E2 repeated at 128 / 256 / 512 words per chunk. Owner: Guneet (Member 2).
Output: results/e2_size_sweep.csv, same columns as results/e2_qasper.csv.

Question: does the position effect (start / middle / end) change with chunk size?
Everything else is as in E2: same questions (seed 42), same ~2,000-token budget, same
model. With 512-word chunks only about three chunks fit in the budget, so "middle"
is one chunk from each edge; 1,024 would leave one chunk and no position to vary.

Each (chunker, size, position) is saved when it finishes and skipped on a re-run.

Usage from a notebook:
    import e2_size_sweep as sweep
    sweep.run(n=10, out="results/e2_size_sweep_test.csv")   # quick check
    df = sweep.run(n=100)                                    # full run
    sweep.summarize(df)                                      # accuracy per chunker x size x position
    sweep.run(chunkers=["fixed", "recursive"])               # only some chunkers
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import e2_chunk_position as e2   # noqa: E402

SIZES = (128, 256, 512)


def run(n=100, sizes=SIZES, budget=2000, out="results/e2_size_sweep.csv", generate_fn=None, chunkers=None):
    """Run E2 once per chunk size into one CSV. `chunkers`: names from e2.CHUNKERS, default all."""
    all_chunkers = e2.CHUNKERS
    if chunkers is not None:
        unknown = [name for name in chunkers if name not in all_chunkers]
        if unknown:
            raise ValueError(f"unknown chunkers {unknown}; choose from {list(all_chunkers)}")
        e2.CHUNKERS = {name: all_chunkers[name] for name in chunkers}
    try:
        df = None
        for size in sizes:
            print(f"=== size {size} ===", flush=True)
            df = e2.run(n=n, size=size, budget=budget, out=out, generate_fn=generate_fn)
    finally:
        e2.CHUNKERS = all_chunkers
    return df


def summarize(df, metric="acc"):
    """Mean metric per chunker x size x position, plus the gap. Accuracy by default:
    QASPER F1 stays flat because the model answers in full sentences."""
    return e2.summarize(df, metric)


if __name__ == "__main__":
    print(summarize(run(int(sys.argv[1]) if len(sys.argv) > 1 else 100)))

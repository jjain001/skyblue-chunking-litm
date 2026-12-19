"""End-to-end demo: one QASPER question through the whole pipeline, evidence at start / middle / end.
Owner: Jayesh (M1). About 2-3 minutes on a Kaggle T4 (most of it loading Qwen).

    python experiments/demo.py                              # question 0, sentence chunker
    python experiments/demo.py --question 5 --chunker fixed
    python experiments/demo.py --no-model                   # everything except generation (no GPU)

Steps, exactly as in E2 (experiments/e2_chunk_position.py):
  1. load one QASPER question and its paper (same seed-42 sample as every experiment)
  2. chunk the paper with the chosen chunker
  3. find the evidence chunk by character offsets; every other chunk without evidence is a distractor
  4. rank the distractors against the question (bge-small + FAISS)
  5. build a ~2,000-token context with the evidence chunk at the start, middle or end
  6. answer with Qwen2.5-3B-Instruct (greedy) and score against the gold answers
"""
import argparse
import os
import sys
from functools import partial

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import e2_chunk_position as e2                     # noqa: E402  same prepare() and settings as E2
from chunkers import fixed, recursive, semantic, sentence, structure   # noqa: E402
from context_builder import build_context          # noqa: E402
from eval import score                              # noqa: E402

CHUNKERS = {"fixed": fixed.chunk, "fixed_overlap": partial(fixed.chunk, overlap=50), "recursive": recursive.chunk,
            "sentence": sentence.chunk, "semantic": semantic.chunk, "structure": structure.chunk}


def short(text, n=160):
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n - 3] + "..."


def run(ex, chunker="sentence", size=200, budget=2000, generate_fn=None, show=print):
    """Run one example through the pipeline; returns one row per position."""
    show(f"\nQUESTION   {ex['question']}")
    show(f"GOLD       {' | '.join(ex['answers'][:3])}   ({ex.get('answer_type', '?')})")
    show(f"PAPER      {ex.get('title', ex.get('paper_id', ''))}: {len(ex['document'].split()):,} words")

    chunks, info = e2.prepare(ex, CHUNKERS[chunker], size)
    if chunks is None:
        show("No chunk covers the evidence for this question; try another --question.")
        return []
    show(f"\nCHUNKS     {chunker}, size {size}: {info['n_chunks']} chunks; the evidence chunk holds "
         f"{info['evidence_coverage']:.0%} of the first evidence paragraph")
    show(f"EVIDENCE   {short(chunks[0].text)}")
    for i, c in enumerate(chunks[1:4], 1):
        show(f"DISTRACTOR {i} (retrieval rank {i}): {short(c.text, 120)}")

    rows = []
    for position in e2.POSITIONS:
        context = build_context(chunks, 0, position, budget)
        docs = context.split("\n\nDocument [")
        where = next(i for i, d in enumerate(docs, 1) if chunks[0].text in d)
        show(f"\n--- evidence at the {position.upper()}: document {where} of {len(docs)}, "
             f"{len(context.split()):,} words of context")
        if generate_fn is None:
            rows.append({"position": position, "evidence_doc": f"{where}/{len(docs)}", "answer": "(not generated)", "acc": None, "f1": None})
            continue
        answer = generate_fn(ex["question"], context, max_new_tokens=e2.MAX_NEW_TOKENS)
        s = score(answer, ex["answers"])
        show(f"ANSWER     {short(answer, 300)}")
        show(f"SCORE      accuracy {s['acc']}  ·  token F1 {s['f1']:.2f}")
        rows.append({"position": position, "evidence_doc": f"{where}/{len(docs)}", "answer": short(answer, 60), **s})

    show("\nSUMMARY")
    show(f"{'position':<9} {'evidence':<9} {'acc':>4} {'F1':>5}")
    for r in rows:
        acc = "-" if r["acc"] is None else r["acc"]
        f1 = "-" if r["f1"] is None else f"{r['f1']:.2f}"
        show(f"{r['position']:<9} {r['evidence_doc']:<9} {acc:>4} {f1:>5}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--question", type=int, default=0, help="index into the 100-question sample (0-99)")
    ap.add_argument("--chunker", default="sentence", choices=sorted(CHUNKERS))
    ap.add_argument("--size", type=int, default=200, help="chunk size in words")
    ap.add_argument("--budget", type=int, default=2000, help="context budget in tokens")
    ap.add_argument("--no-model", action="store_true", help="skip generation (no GPU needed)")
    args = ap.parse_args()

    from data.loaders import load_qasper
    ex = load_qasper("validation", 100)[args.question]
    generate_fn = None
    if not args.no_model:
        print("loading Qwen2.5-3B-Instruct (first run downloads ~6 GB)...", flush=True)
        from generator import generate as generate_fn
    run(ex, args.chunker, args.size, args.budget, generate_fn)


if __name__ == "__main__":
    main()

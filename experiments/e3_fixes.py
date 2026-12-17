"""E3: do ordering fixes help when the evidence starts in the middle? Owner: Member 3.
Variants: default, edge_order, query_both_ends, combined.
Output: results/e3_qasper.csv, one row per question per variant, with columns
id, variant, evidence_rank, answer, acc, f1 (plus n_docs = documents in the context).

Usage from a notebook:
    import e3_fixes as e3
    e3.run(n=10, out="results/e3_qasper_test.csv")   # quick check
    e3.run(n=100)                                    # full run
"""
import os

import pandas as pd

import e2_chunk_position as e2          # also puts src/ on the import path
from chunkers import fixed
from context_builder import _tokens
from data.loaders import load_qasper
from ordering import edge_order, query_both_ends

VARIANTS = ["default", "edge_order", "query_both_ends", "combined"]


def select_middle(chunks, budget):
    """Same chunks as build_context(chunks, 0, "middle", budget), but as a list."""
    evidence = chunks[0]
    selected, used = [], _tokens(evidence.text)
    for c in chunks[1:]:                         # add distractors until the budget is full
        if used + _tokens(c.text) > budget:
            break
        selected.append(c)
        used += _tokens(c.text)
    selected.insert(len(selected) // 2, evidence)
    return selected


def format_context(chunks):
    """Number the chunks the same way build_context does."""
    return "\n\n".join(f"Document [{i + 1}] {c.text}" for i, c in enumerate(chunks))


def make_contexts(question, chunks, budget):
    """Return {variant: (context, evidence_rank)} and the number of documents used."""
    from retrieval import retrieve               # imported here: loads the embedding model

    evidence = chunks[0]
    middle = select_middle(chunks, budget)
    default_ctx = e2.build_context(chunks, 0, "middle", budget)
    assert format_context(middle) == default_ctx   # both must use exactly the same chunks

    # Rank the same chunks, evidence included, then move the best ones to the edges.
    ranked = [c for c, _ in retrieve(question, middle, k=len(middle))]
    edged = edge_order(ranked)
    edge_ctx = format_context(edged)

    mid_rank = middle.index(evidence) + 1        # 1-based position in the context
    edge_rank = edged.index(evidence) + 1
    contexts = {
        "default": (default_ctx, mid_rank),
        "edge_order": (edge_ctx, edge_rank),
        "query_both_ends": (query_both_ends(question, default_ctx), mid_rank),
        "combined": (query_both_ends(question, edge_ctx), edge_rank),
    }
    return contexts, len(middle)


def run(n=100, size=200, budget=2000, out="results/e3_qasper.csv", generate_fn=None):
    """Run the four variants on n QASPER questions. Finished variants are skipped."""
    if generate_fn is None:
        from generator import generate as generate_fn   # loads Qwen on the GPU

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    # keep_default_na=False: an answer such as "None" must stay text, not become NaN
    rows = pd.read_csv(out, keep_default_na=False).to_dict("records") if os.path.exists(out) else []

    # Build all contexts once; every variant then sees the same questions and chunks.
    prepared = []
    for ex in load_qasper("validation", n):
        chunks, _ = e2.prepare(ex, fixed.chunk, size)
        if chunks is None:
            print(f"skipped {ex['id']}: no chunk covers the evidence", flush=True)
            continue
        contexts, n_docs = make_contexts(ex["question"], chunks, budget)
        prepared.append((ex, contexts, n_docs))
    ids = {ex["id"] for ex, _, _ in prepared}

    for variant in VARIANTS:
        if ids <= {r["id"] for r in rows if r["variant"] == variant}:
            print(f"{variant}: already done", flush=True)
            continue
        rows = [r for r in rows if r["variant"] != variant]   # drop an incomplete earlier run

        for j, (ex, contexts, n_docs) in enumerate(prepared):
            context, rank = contexts[variant]
            answer = generate_fn(ex["question"], context, max_new_tokens=e2.MAX_NEW_TOKENS)
            rows.append({"id": ex["id"], "variant": variant, "evidence_rank": rank,
                         "answer": answer, **e2.score(answer, ex["answers"]), "n_docs": n_docs})
            if j % 25 == 0:
                print(f"  {variant}: {j}/{len(prepared)}", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)           # save after every variant

    return pd.DataFrame(rows)


def summarize(df):
    """Mean acc and F1 per variant, and the difference from default."""
    table = df.groupby("variant")[["acc", "f1"]].mean().reindex(VARIANTS)
    table["acc_vs_default"] = table["acc"] - table.loc["default", "acc"]
    table["f1_vs_default"] = table["f1"] - table.loc["default", "f1"]
    return table.round(3)

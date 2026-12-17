"""E2 on MultiHop-RAG, retrieval only: how much of the evidence does each chunker
let retrieval find? Owner: Harsh (Member 4). No LLM, so it runs in minutes.
Output: results/e2_multihop_recall.csv, one row per strategy and size.

For each chunker:
  1. Chunk all 609 articles and embed every chunk once (bge-small, as in retrieval.py).
  2. For each question, take the top-k chunks from the whole corpus.
  3. fact_recall@k:    share of the question's evidence sentences that sit inside
                       (overlap) one of the top-k chunks. The main number.
     article_recall@k: share of the evidence articles with at least one top-k chunk.
Chunk length differs by strategy (the size cap is a maximum), and longer chunks
find more facts just by holding more text, so mean_chunk_words is reported too.
"""
import os
import sys
from collections import defaultdict

import faiss
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

from data.loaders import load_multihop_corpus, load_multihop_rag   # noqa: E402
from e2_chunk_position import CHUNKERS                             # noqa: E402  same strategy list as QASPER E2
from eval import recall_at_k                                       # noqa: E402
from retrieval import QUERY_PREFIX, embedder                       # noqa: E402

KS = (5, 10)


def _overlap(a_start, a_end, b_start, b_end):
    return min(a_end, b_end) > max(a_start, b_start)


def evaluate(chunk_fn, size, articles, questions):
    """Recall numbers for one chunker."""
    chunks = []                                     # (article id, Chunk) for the whole corpus
    for a in articles:
        chunks += [(a["id"], c) for c in chunk_fn(a["body"], size=size)]

    vecs = embedder.encode([c.text for _, c in chunks], normalize_embeddings=True, batch_size=64)
    index = faiss.IndexFlatIP(vecs.shape[1])        # normalised vectors: inner product = cosine
    index.add(vecs)
    q_vecs = embedder.encode([QUERY_PREFIX + q["question"] for q in questions],
                             normalize_embeddings=True, batch_size=64)
    _, top = index.search(q_vecs, max(KS))

    sums = defaultdict(float)
    for q, ranked in zip(questions, top):
        for k in KS:
            hits = [chunks[i] for i in ranked[:k]]
            found = sum(any(art == url and _overlap(c.start, c.end, s, e) for art, c in hits)
                        for url, s, e in q["evidence_spans"])
            sums[f"fact_recall@{k}"] += found / len(q["evidence_spans"])
            sums[f"article_recall@{k}"] += recall_at_k([art for art, _ in hits],
                                                        [url for url, _, _ in q["evidence_spans"]], k)

    result = {"n_questions": len(questions), "n_chunks": len(chunks),
              "mean_chunk_words": round(sum(len(c.text.split()) for _, c in chunks) / len(chunks), 1)}
    result.update({name: round(total / len(questions), 4) for name, total in sums.items()})
    return result


def run(n=None, size=200, out="results/e2_multihop_recall.csv"):
    """n=None uses all 2,255 questions with evidence; retrieval is cheap, so more questions = less noise."""
    articles, questions = load_multihop_corpus(), load_multihop_rag(n)
    rows = []
    for name, chunk_fn in CHUNKERS.items():
        try:
            result = evaluate(chunk_fn, size, articles, questions)
        except NotImplementedError:
            print(f"{name}: not implemented yet, skipped", flush=True)
            continue
        overlap = getattr(chunk_fn, "keywords", {}).get("overlap", 0)
        rows.append({"strategy": name, "size": size, "overlap": overlap, **result})
        print(rows[-1], flush=True)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(run(int(sys.argv[1]) if len(sys.argv) > 1 else None))

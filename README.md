# Sky Blue · Chunking vs Lost in the Middle

Deep Learning course project, Group Sky Blue.

**Question:** does the way we chunk documents change how badly a language model "loses the middle" of its context, and can position-aware chunking and ordering reduce it?

Builds on Liu et al., *Lost in the Middle: How Language Models Use Long Contexts* (arXiv 2307.03172), which used fixed ~100-token Wikipedia passages and never varied the chunking.

**What is existing and what is ours.** The chunking strategies, edge ordering and putting the question at both ends of the context are existing ideas. Our contribution is (a) a controlled study of chunking strategy × evidence position on the Lost in the Middle effect, and (b) *position-aware chunking*: chunking combined with edge ordering and the question at both ends, compared with the default.

## Experiments

| ID | Question | Data | Script | Output |
|---|---|---|---|---|
| **E1** | Does the U-shaped position curve appear in our model? (replication, compared with the paper) | Lost in the Middle NQ-Open, 20 documents, 200 questions | `experiments/e1_replicate.py` | `results/e1_litm.csv`, `e1_litm.png` |
| **E2** | How do chunking strategy and chunk size change position sensitivity? | QASPER (100 questions) | `experiments/e2_chunk_position.py` | `results/e2_qasper.csv` |
| **E2b** | Which chunker lets retrieval find the evidence? (retrieval only, no LLM) | MultiHop-RAG | `experiments/e2_multihop_recall.py` | `results/e2_multihop_recall.csv` |
| **E2c** | Does the position effect change with chunk size? 128 / 256 / 512 words | QASPER (100 questions) | `experiments/e2_size_sweep.py` | `results/e2_size_sweep.csv` |
| **E3** | Do position-aware fixes reduce the drop when the evidence is in the middle? Variants: default, edge order, question at both ends, combined | QASPER (100 questions) | `experiments/e3_fixes.py` | `results/e3_qasper.csv` |

Fixed settings in every experiment: generator **Qwen2.5-3B-Instruct**, greedy decoding; embeddings **BAAI/bge-small-en-v1.5** + FAISS; context budget **~2,000 tokens**; random seed **42**, so every setting sees the same questions.

**Chunk size is counted in words**, not model tokens (about 1.3 tokens per word). E2 and E3 use 200 words; the size sweep uses 128 / 256 / 512 (1,024 would fill the whole budget with one chunk, so position could not vary).

## Results so far

**E1, Lost in the Middle replication (NQ-Open, 20 documents, 200 questions):**

| Gold document position | 1 | 5 | 10 | 15 | 20 | Closed-book |
|---|---|---|---|---|---|---|
| Qwen2.5-3B (ours) | 55.0% | 48.5% | 46.0% | 47.0% | 55.0% | 20.5% |
| GPT-3.5-Turbo (paper) | 75.8% | | 53.8% | | | 56.1% |

The U-shape replicates: a 9-point drop from the edges to the middle.

**E2, QASPER (100 questions, size 200), accuracy start / middle / end:**

| Chunker | Start | Middle | End |
|---|---|---|---|
| fixed | 33% | 31% | 35% |
| fixed + 50-word overlap | 31% | 26% | 33% |

Recursive, semantic, sentence-based and structure-aware results are added on the final run. Report accuracy first: QASPER F1 stays low (~0.18) because the model answers in full sentences.

## Repository layout

```
src/
  data/loaders.py    QASPER and MultiHop-RAG loaders, fixed question samples  (Harsh)
  chunkers/          chunking strategies, one shared interface
    fixed.py           fixed-size, optional overlap                          (Jayesh)
    recursive.py       paragraph → sentence → word splitting                 (Guneet)
    sentence.py        pack whole sentences up to the size limit             (Guneet)
    semantic.py        cut where neighbouring sentences change topic         (Guneet)
    sentences.py       sentence boundaries with exact offsets (shared)       (Guneet)
    structure.py       one chunk per "## " section, long sections split      (Prateek)
  context_builder.py fill a token budget, place evidence at start/middle/end (Jayesh)
  retrieval.py       bge-small embeddings + FAISS top-k                      (Jayesh)
  generator.py       Qwen2.5-3B, greedy answer                               (Jayesh)
  ordering.py        edge ordering, question at both ends (E3)               (Prateek)
  eval.py            accuracy, token F1, position gap, Recall@k              (Harsh)
experiments/         one script per experiment; each writes a CSV to results/
results/             CSV outputs, one row per question per setting
notebooks/           kaggle_setup.ipynb (setup), e2_run.ipynb (E2 runs)
tests/               pytest tests (offline ones run anywhere; data tests download QASPER/MultiHop-RAG)
```

## Shared interfaces

| Function | Module | Input → Output |
|---|---|---|
| `chunk(doc, size, overlap)` | `chunkers/*` | text → list of `Chunk`; `size` in words |
| `build_context(chunks, evidence_idx, position, budget)` | `context_builder.py` | chunks → prompt context string |
| `retrieve(query, chunks, k)` | `retrieval.py` | query + chunks → ranked list of `(Chunk, score)` |
| `generate(question, context)` | `generator.py` | strings → answer string |
| `score(answer, gold_answers)` | `eval.py` | answer + gold answers → `{"acc": 0/1, "f1": 0..1}` |

`Chunk` (in `src/chunkers/base.py`) has `text`, `start`, `end` and `meta`. **Every chunker must give exact character offsets: `doc[c.start:c.end] == c.text`.** E2 finds the evidence chunk from these offsets. A new chunker is added to E2 with one line in `CHUNKERS` in `experiments/e2_chunk_position.py`.

## Running

On Kaggle (GPU T4, Internet on, `GITHUB_TOKEN` secret attached), clone the repo and add `src/` and `experiments/` to the path, as in `notebooks/kaggle_setup.ipynb`. Then, from a notebook:

```python
import e1_replicate, e2_chunk_position as e2, e2_multihop_recall as e2b, e3_fixes as e3
e2.run(n=10, out="results/e2_qasper_test.csv")   # quick check first
e2.run(n=100)                                     # full run; skips settings already in the CSV
e2b.run()                                         # retrieval only, a few minutes
e3.run(n=100)
e1_replicate.run(n=200)                           # needs the Lost in the Middle data in /kaggle/working/litm
```

Every script saves after each setting and resumes on a re-run. Tests: `python -m pytest -q tests`.

## Team workflow

- **GitHub is the source of truth.** Kaggle only runs the code. `/kaggle/working` is wiped when a session ends, so push before you stop.
- **One branch per person**, merged into `main` through a pull request after a test run.
- **Commit from your own GitHub account**: the commit history is the record of individual contributions.
- **Test on 10 questions before a full run.**

## Owners

| Member | Modules | Experiment |
|---|---|---|
| Jayesh Jain (M1) | `generator.py`, `retrieval.py`, `context_builder.py`, `chunkers/fixed.py` | E1, SOTA comparison, confidence intervals, report |
| Guneet Singh (M2) | `chunkers/recursive.py`, `chunkers/sentence.py`, `chunkers/semantic.py`, `chunkers/sentences.py` | Chunk-size sweep (`e2_size_sweep.py`) |
| Prateek Anand (M3) | `chunkers/structure.py`, `ordering.py` | E3 (our contribution) |
| Harsh Arora (M4) | `data/loaders.py`, `eval.py` | E2 main table, MultiHop-RAG recall |

## References

- Liu et al., 2023. *Lost in the Middle: How Language Models Use Long Contexts.* arXiv 2307.03172. Data: https://github.com/nelson-liu/lost-in-the-middle
- Dasigi et al., 2021. *A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers* (QASPER).
- Tang and Yang, 2024. *MultiHop-RAG: Benchmarking Retrieval-Augmented Generation for Multi-Hop Queries.*
- Sarthi et al., 2024. *RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval.* arXiv 2401.18059
- Chen et al., 2023. *Dense X Retrieval: What Retrieval Granularity Should We Use?* arXiv 2312.06648

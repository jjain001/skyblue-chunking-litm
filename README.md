# Sky Blue · Chunking vs Lost in the Middle

Deep Learning course project, Group Sky Blue.

**Question:** does the way we chunk documents change how badly a language model "loses the middle" of its context, and can position-aware chunking and ordering reduce it?

Builds on Liu et al., *Lost in the Middle: How Language Models Use Long Contexts* (arXiv 2307.03172), which used fixed ~100-token Wikipedia passages and never varied the chunking.

**What is existing and what is ours.** The chunking strategies, edge ordering and putting the question at both ends of the context are existing ideas. Our contribution is (a) a controlled study of chunking strategy × evidence position on the Lost in the Middle effect, and (b) *position-aware chunking*: chunking combined with edge ordering and the question at both ends, compared with the default.

## Experiments

| ID | Question | Data | Script | Output |
|---|---|---|---|---|
| **E1** | Does the U-shaped position curve appear in our model? (replication, compared with the paper) | Lost in the Middle NQ-Open, 20 documents, 200 questions | `experiments/e1_replicate.py` | `results/e1_litm.csv`, `e1_litm.png` |
| **E2** | How do chunking strategy and chunk size change position sensitivity? | QASPER (100 questions) | `experiments/e2_chunk_position.py`, `e2_report.py` | `results/e2_qasper_all.csv` (combined from `e2_qasper.csv`, `_part2`, `_part3`), `e2_table.csv`, `e2_accuracy.png` |
| **E2b** | Which chunker lets retrieval find the evidence? (retrieval only, no LLM) | MultiHop-RAG | `experiments/e2_multihop_recall.py` | `results/e2_multihop_recall.csv` |
| **E2c** | Does the position effect change with chunk size? 128 / 256 / 512 words | QASPER (100 questions) | `experiments/e2_size_sweep.py` | `results/e2_size_sweep.csv` |
| **E3** | Do position-aware fixes reduce the drop when the evidence is in the middle? Variants: default, edge order, question at both ends, combined | QASPER (100 questions) | `experiments/e3_fixes.py` | `results/e3_qasper.csv` |
| **CI** | 95% confidence intervals for every table (paired bootstrap over questions, 10,000 resamples; Wilson for E1) | all of the above | `experiments/bootstrap_ci.py` | `results/ci_*.csv` |

Fixed settings in every experiment: generator **Qwen2.5-3B-Instruct**, greedy decoding; embeddings **BAAI/bge-small-en-v1.5** + FAISS; context budget **~2,000 tokens**; random seed **42**, so every setting sees the same questions.

**Chunk size is counted in words**, not model tokens (about 1.3 tokens per word). E2 and E3 use 200 words; the size sweep uses 128 / 256 / 512 (1,024 would fill the whole budget with one chunk, so position could not vary).

## Results

Accuracy, the main metric (QASPER F1 stays at ~0.18 for every setting because the model answers in full sentences). Brackets: 95% confidence intervals from `results/ci_*.csv`. **Middle dip** = (start + end) / 2 − middle, in points.

**E1, Lost in the Middle replication (NQ-Open, 20 documents, 200 questions):**

| Gold document position | 1 | 5 | 10 | 15 | 20 | Closed-book |
|---|---|---|---|---|---|---|
| Qwen2.5-3B (ours) | 46.5% | 40.0% | 37.0% | 37.5% | 44.0% | 15.5% |
| GPT-3.5-Turbo (paper) | 75.8% | | 53.8% | | | 56.1% |

The U-shape replicates: middle dip 8.3 points [0.0, 16.5], borderline at n = 200.

**E2, QASPER (100 questions, size 200):**

| Chunker | Start | Middle | End | Overall | Middle dip |
|---|---|---|---|---|---|
| sentence | 40% | 39% | 35% | 38.0% | −1.5 [−7.0, 4.0] |
| semantic | 39% | 34% | 37% | 36.7% | 4.0 [−1.5, 9.5] |
| structure | 35% | 36% | 34% | 35.0% | −1.5 [−7.5, 4.5] |
| recursive | 36% | 33% | 33% | 34.0% | 1.5 [−3.0, 6.5] |
| fixed | 33% | 31% | 35% | 33.0% | 3.0 [−2.0, 8.0] |
| fixed + 50-word overlap | 31% | 26% | 33% | 30.0% | 6.0 [0.0, 12.0] |

Sentence-based minus fixed, overall: +5.0 points [−0.3, 10.7]. **E2b (MultiHop-RAG, 2,255 questions):** fact recall@5 from 0.292 (semantic) to 0.326 (sentence).

**E2c, size sweep (recursive):** overall 32.3% at 128 words, 34.0% at 200, 33.7% at 256, 34.3% at 512; no middle dip differs from zero.

**E3, ordering fixes (evidence in the middle, fixed chunker):** default 31%, edge order 30% (−1 [−7, 5]), question at both ends 28% (−3 [−10, 4]), combined 25% (−6 [−12, 0]). No fix helps.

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
experiments/         one script per experiment; each writes a CSV to results/; demo.py runs one question end to end
                     (e2_report.py combines E2 parts; bootstrap_ci.py adds confidence intervals;
                     make_figures.py draws the size-sweep and E3 charts)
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

## Quick demo: the whole pipeline on one question

One QASPER question goes through every stage (load, chunk, find the evidence, rank distractors, place the evidence at start / middle / end, generate, score). About 2-3 minutes on a Kaggle T4, most of it loading Qwen:

```bash
python experiments/demo.py                              # question 0, sentence chunker
python experiments/demo.py --question 5 --chunker fixed # any of the 100 sample questions, any chunker
python experiments/demo.py --no-model                   # everything except generation, no GPU needed
```

It prints the question and gold answers, the chunks, the evidence chunk and its top distractors, then for each position where the evidence landed, the model's answer and its accuracy and F1.

## Reproducing all results

On Kaggle (GPU T4, Internet on, `GITHUB_TOKEN` secret attached), clone the repo and add `src/` and `experiments/` to the path, as in `notebooks/kaggle_setup.ipynb`. Run in this order (times are for a single T4):

| Step | Command | Time | Output |
|---|---|---|---|
| 1. Setup | `notebooks/kaggle_setup.ipynb`; for E1 also clone `github.com/nelson-liu/lost-in-the-middle` to `/kaggle/working/litm` | 5 min | |
| 2. E1 | `e1_replicate.run(n=200)` | ~1.5 h | `results/e1_litm.csv` |
| 3. E2 | `e2.run(n=100)` (or split chunkers across accounts with `e2.CHUNKERS = {...}` and `out=`) | ~1 h per 2 chunkers | `results/e2_qasper*.csv` |
| 4. E2b | `e2b.run()` (retrieval only) | minutes | `results/e2_multihop_recall.csv` |
| 5. E2c | `sweep.run(n=100, chunkers=["recursive"])` | ~1.5 h | `results/e2_size_sweep.csv` |
| 6. E3 | `e3.run(n=100)` | ~1 h | `results/e3_qasper.csv` |
| 7. Tables, intervals, figures (CPU) | `python experiments/e2_report.py && python experiments/bootstrap_ci.py && python experiments/make_figures.py` | < 1 min | `e2_table.csv`, `e2_accuracy.png`, `ci_*.csv`, `e2c_size_sweep.png`, `e3_fixes.png` |

```python
import e1_replicate, e2_chunk_position as e2, e2_multihop_recall as e2b, e2_size_sweep as sweep, e3_fixes as e3
e2.run(n=10, out="results/e2_qasper_test.csv")   # quick check first
```

Step 7 needs no GPU: it rebuilds every table, interval and figure from the CSVs already in `results/`. Every script saves after each setting and resumes on a re-run. Tests: `python -m pytest -q tests` (the ones that download QASPER or MultiHop-RAG need internet).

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

# Sky Blue · Chunking vs Lost in the Middle

Deep Learning course project, Group Sky Blue.

**Question:** does the way we chunk documents change how badly a language model "loses the middle" of its context, and can position-aware chunking and ordering reduce it?

Builds on Liu et al., *Lost in the Middle: How Language Models Use Long Contexts* (arXiv 2307.03172), which only used fixed ~100-token Wikipedia passages and never varied the chunking.

## Experiments

| ID | Question | Data |
|---|---|---|
| **E1** | Does the U-shaped position curve appear in our model? (replication, compared with the paper) | Lost in the Middle NQ-Open multi-document QA |
| **E2** | How do chunking strategy and chunk size change position sensitivity? | QASPER, MultiHop-RAG |
| **E3** | Do position-aware fixes (edge ordering, parent-child, query at both ends) reduce the drop? | QASPER, MultiHop-RAG |

## Repository layout

```
src/
  data/              dataset loaders and fixed question samples      (Member 4)
  chunkers/          chunking strategies, one shared interface        (Members 2, 4; fixed-size: Jayesh)
  context_builder.py fill a token budget, place evidence at a position (Jayesh)
  retrieval.py       embeddings + FAISS + top-k                       (Jayesh)
  generator.py       load the LLM and generate answers                (Jayesh)
  ordering.py        position-aware fixes for E3                      (Member 3)
  eval.py            accuracy, F1, position gap, Recall@k             (Member 4)
experiments/         one script per experiment, each writes a CSV to results/
results/             small CSV outputs only
notebooks/           Kaggle setup notebook
demo/                Gradio demo
```

## Shared interfaces (agree before coding)

Every module must keep these inputs and outputs so the pieces fit together. Change them only after the team agrees.

| Function | Module | Input → Output |
|---|---|---|
| `chunk(doc, size, overlap)` | `chunkers/*` | text → list of `Chunk` |
| `build_context(chunks, evidence_idx, position, budget)` | `context_builder.py` | chunks → prompt context string |
| `retrieve(query, chunks, k)` | `retrieval.py` | query + chunks → ranked list of `(Chunk, score)` |
| `generate(question, context)` | `generator.py` | strings → answer string |
| `score(answer, gold_answers)` | `eval.py` | answer + list of gold answers → `{"acc": .., "f1": ..}` |

`Chunk` is defined in `src/chunkers/base.py`.

## Setup on Kaggle

1. Kaggle account with a **verified phone number** (needed for GPU and internet).
2. Notebook settings: **Accelerator: GPU T4 x2**, **Internet: On**.
3. Add-ons → Secrets → add `GITHUB_TOKEN` (a GitHub fine-grained token with *Contents: Read and write* on this repo) and attach it to the notebook.
4. Import `notebooks/kaggle_setup.ipynb` (File → Import notebook), set your branch name in the first cell, and run it.
5. Setup works when the model test cell prints `Paris`.

## Team workflow

- **GitHub is the source of truth.** Kaggle only runs the code. `/kaggle/working` is wiped when a session ends, so push before you stop.
- **One branch per person:** `jayesh/pipeline`, `m2/chunkers`, `m3/ordering`, `m4/data-eval`.
- **Edit only your own module files** to avoid conflicts.
- **Merge into `main` through a pull request**, reviewed by one teammate.
- **Test on 5 questions before a full run.** Stop the Kaggle session when done to save GPU hours.
- Write results to `results/<experiment>_<config>.csv`.

## Owners

| Member | Modules | Experiment |
|---|---|---|
| Jayesh (coordinator) | `generator.py`, `retrieval.py`, `context_builder.py`, `chunkers/fixed.py` | E1, SOTA comparison |
| Member 2 | `chunkers/recursive.py`, `chunkers/semantic.py` | Chunk-size sweep |
| Member 3 | `ordering.py`, `chunkers/parent_child.py` | E3 (our contribution) |
| Member 4 | `data/`, `chunkers/structure.py`, `eval.py` | E2 main table |

## References

- Liu et al., 2023. *Lost in the Middle: How Language Models Use Long Contexts.* arXiv 2307.03172. Data: https://github.com/nelson-liu/lost-in-the-middle
- Dasigi et al., 2021. *QASPER.*
- Tang and Yang, 2024. *MultiHop-RAG.*
- Sarthi et al., 2024. *RAPTOR.* arXiv 2401.18059
- Chen et al., 2023. *Dense X Retrieval.* arXiv 2312.06648

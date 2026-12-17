"""Dataset loaders. Owner: Harsh (Member 4).

Each loader returns a list of dicts with at least:
    {"id", "question", "answers": list[str], "document" or "passages", "evidence"}
and uses a fixed random seed so every experiment sees the same questions.
Downloads are cached in <repo>/data_cache/ (git-ignored), so only the first call needs internet.
"""
import json
import os
import random
import tarfile
import urllib.request

SEED = 42
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data_cache")


def _download(url: str, path: str) -> str:
    """Fetch url to path once; later calls reuse the file."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"downloading {url}", flush=True)
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)   # rename only when complete, so a broken download is not reused
    return path


def _seeded_take(items: list, n: int | None) -> list:
    """Shuffle with SEED and take the first n. Because we shuffle the whole list
    and then cut, the n=10 sample is the first 10 of the n=100 sample."""
    items = list(items)
    random.Random(SEED).shuffle(items)
    return items if n is None else items[:n]


def load_litm_nq(num_docs: int = 20, gold_position: int = 0, n: int | None = None) -> list[dict]:
    """Lost in the Middle NQ-Open multi-document QA (github.com/nelson-liu/lost-in-the-middle).
    Not needed: E1 reads these files directly in experiments/e1_replicate.py."""
    raise NotImplementedError


# ---------------------------------------------------------------- QASPER
# Questions about NLP papers (Dasigi et al., 2021). The Hugging Face copy
# (allenai/qasper) is a loading script that datasets>=4 refuses to run, so we
# read AllenAI's original JSON release instead; the content is the same.
QASPER_URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
QASPER_FILES = {"train": "qasper-train-v0.3.json", "validation": "qasper-dev-v0.3.json"}


def _qasper_json(split: str) -> dict:
    name = QASPER_FILES[split]
    path = os.path.join(CACHE, "qasper", name)
    if not os.path.exists(path):
        tgz = _download(QASPER_URL, os.path.join(CACHE, "qasper", "qasper-train-dev-v0.3.tgz"))
        with tarfile.open(tgz) as tar:          # read the one file we need by name (no extractall)
            data = tar.extractfile(name).read()
        with open(path, "wb") as f:
            f.write(data)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _paper_to_document(paper: dict) -> str:
    """One plain-text document per paper: title, abstract, then each section.
    Headings are written as Markdown ("# title", "## section") so the structure
    chunker can find section boundaries from the text alone."""
    parts = [f"# {paper['title'].strip()}", "## Abstract", paper["abstract"].strip()]
    for section in paper["full_text"]:
        parts.append(f"## {(section['section_name'] or '').strip()}")
        parts.extend(p.strip() for p in section["paragraphs"] if p.strip())
    return "\n\n".join(parts)


def _qasper_answers(annotations: list[dict]) -> tuple[list[str], str]:
    """Gold answers from all annotators who found the question answerable.

    One string per annotator, as in the official QASPER scorer (spans joined
    with ", " / free-form text / "Yes" or "No"), then each extractive span on its
    own, so a list answer still counts as found when the model names a single item.
    Returns (answers, type of the first annotator's answer)."""
    golds, spans, types = [], [], []
    for a in annotations:
        if a["extractive_spans"]:
            golds.append(", ".join(a["extractive_spans"]))
            spans.extend(a["extractive_spans"])
            types.append("extractive")
        elif a["free_form_answer"].strip():
            golds.append(a["free_form_answer"].strip())
            types.append("abstractive")
        elif a["yes_no"] is not None:
            golds.append("Yes" if a["yes_no"] else "No")
            types.append("yes_no")
    answers = list(dict.fromkeys(g for g in golds + spans if g.strip()))   # dedupe, keep order
    return answers, (types[0] if types else "none")


def load_qasper(split: str = "validation", n: int | None = None) -> list[dict]:
    """QASPER questions with the full paper as one document.

    Each item: id, paper_id, title, question, answers (list[str]), answer_type,
    document (str), evidence (list[str] of paragraphs), evidence_spans (list of
    (start, end) character offsets of those paragraphs in document).

    Kept: questions with at least one answerable annotation and at least one
    evidence paragraph found in the paper text. Evidence that points at a
    table or figure ("FLOAT SELECTED: ...") is dropped, since the text has no
    tables. E2 needs evidence_spans to find which chunk holds the evidence.
    """
    if split not in QASPER_FILES:
        raise ValueError(f"split must be one of {list(QASPER_FILES)}")

    items = []
    for paper_id, paper in sorted(_qasper_json(split).items()):   # sorted: same order on every machine
        doc = _paper_to_document(paper)
        for qa in paper["qas"]:
            annotations = [a["answer"] for a in qa["answers"] if not a["answer"]["unanswerable"]]
            answers, answer_type = _qasper_answers(annotations)
            if not answers:
                continue

            evidence, spans = [], []
            for a in annotations:
                for para in a["evidence"]:
                    para = para.strip()
                    if not para or para.startswith("FLOAT SELECTED") or para in evidence:
                        continue
                    start = doc.find(para)
                    if start == -1:          # a few evidence strings are not in the released text
                        continue
                    evidence.append(para)
                    spans.append((start, start + len(para)))
            if not evidence:
                continue

            items.append({
                "id": qa["question_id"],
                "paper_id": paper_id,
                "title": paper["title"],
                "question": qa["question"],
                "answers": answers,
                "answer_type": answer_type,
                "document": doc,
                "evidence": evidence,
                "evidence_spans": spans,
            })
    return _seeded_take(items, n)


# ---------------------------------------------------------------- MultiHop-RAG
# News questions whose answer needs 2-4 articles (Tang and Yang, 2024), with a
# shared corpus of 609 articles. Read straight from the dataset's JSON files.
MULTIHOP_URL = "https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main/{}"


def _multihop_json(name: str) -> list:
    path = _download(MULTIHOP_URL.format(name), os.path.join(CACHE, "multihop_rag", name))
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_multihop_corpus() -> list[dict]:
    """The 609 news articles every question retrieves from: id (= url), title, source, body."""
    return [{"id": a["url"], "title": a["title"], "source": a["source"], "body": a["body"]}
            for a in _multihop_json("corpus.json")]


def load_multihop_rag(n: int | None = None) -> list[dict]:
    """MultiHop-RAG questions (n=None: all 2,255 that have evidence).

    Each item: id, question, answers ([answer]), question_type, evidence (list of
    fact sentences), evidence_spans (list of (article id, start, end) offsets of
    each fact in that article's body). Every fact appears verbatim in its article,
    so a retrieved chunk "contains" a fact when their offsets overlap.
    "null_query" questions have no evidence by design and are dropped."""
    bodies = {a["id"]: a["body"] for a in load_multihop_corpus()}
    items = []
    for i, q in enumerate(_multihop_json("MultiHopRAG.json")):
        evidence, spans = [], []
        for e in q["evidence_list"]:
            start = bodies[e["url"]].find(e["fact"])
            if start == -1 or e["fact"] in evidence:
                continue
            evidence.append(e["fact"])
            spans.append((e["url"], start, start + len(e["fact"])))
        if not evidence:
            continue
        items.append({
            "id": f"mhrag-{i}",            # position in the original file
            "question": q["query"],
            "answers": [q["answer"]],
            "question_type": q["question_type"],
            "evidence": evidence,
            "evidence_spans": spans,
        })
    return _seeded_take(items, n)

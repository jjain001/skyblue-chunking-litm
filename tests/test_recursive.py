"""Tests for the recursive chunker. Run from the repo root:  python -m pytest tests/ -q"""
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chunkers.recursive import chunk, count_tokens  # noqa: E402


def make_doc(seed: int, paragraphs: int = 12) -> str:
    """Synthetic document with paragraphs, line breaks and sentences of mixed length."""
    rng = random.Random(seed)
    paras = []
    for _ in range(paragraphs):
        sentences = []
        for _ in range(rng.randint(1, 9)):
            words = [f"w{rng.randint(0, 999)}" for _ in range(rng.randint(3, 40))]
            sentences.append(" ".join(words) + rng.choice([".", "?", "!"]))
        joiner = rng.choice([" ", "\n", "  "])
        paras.append(joiner.join(sentences))
    return rng.choice(["", "\n", "  "]) + "\n\n".join(paras) + rng.choice(["", "\n\n", " "])


def check_invariants(doc: str, chunks, size: int, length_fn=count_tokens):
    covered = [False] * len(doc)
    prev_start = -1
    for i, c in enumerate(chunks):
        assert c.text == doc[c.start:c.end], "offsets must reproduce the text exactly"
        assert c.text == c.text.strip() and c.text, "no empty or whitespace-padded chunks"
        assert length_fn(c.text) <= size, "chunk exceeds the size limit"
        assert c.start > prev_start, "chunks must be in document order"
        assert c.start <= c.meta["core_start"] < c.end
        assert c.meta["index"] == i
        prev_start = c.start
        for j in range(c.start, c.end):
            covered[j] = True
    missed = [j for j, ch in enumerate(doc) if not ch.isspace() and not covered[j]]
    assert not missed, f"{len(missed)} non-whitespace characters are in no chunk"


def test_empty_and_whitespace():
    assert chunk("") == []
    assert chunk("  \n\n \t ") == []


def test_short_document_is_one_chunk():
    doc = "A short document. It fits in one chunk."
    chunks = chunk(doc, size=256)
    assert len(chunks) == 1
    assert (chunks[0].start, chunks[0].end, chunks[0].text) == (0, len(doc), doc)


def test_prefers_paragraph_boundaries():
    paras = [" ".join(f"p{i}w{j}" for j in range(30)) + "." for i in range(6)]
    doc = "\n\n".join(paras)
    chunks = chunk(doc, size=70)  # two 30-word paragraphs fit, three do not
    assert [c.text for c in chunks] == ["\n\n".join(paras[i:i + 2]) for i in (0, 2, 4)]


def test_falls_back_to_sentences_then_words():
    sentences = [" ".join(f"s{i}w{j}" for j in range(12)) + "." for i in range(5)]
    doc = " ".join(sentences)  # one paragraph, one line
    chunks = chunk(doc, size=25)  # two 12-word sentences fit
    assert [c.text for c in chunks] == [" ".join(sentences[0:2]), " ".join(sentences[2:4]), sentences[4]]

    doc = " ".join(f"w{j}" for j in range(100))  # no punctuation at all
    chunks = chunk(doc, size=30)
    check_invariants(doc, chunks, 30)
    assert [count_tokens(c.text) for c in chunks] == [30, 30, 30, 10]


def test_no_overlap_means_disjoint_chunks():
    doc = make_doc(1)
    chunks = chunk(doc, size=64, overlap=0)
    assert len(chunks) > 1
    for a, b in zip(chunks, chunks[1:]):
        assert a.end <= b.start
        assert b.meta["core_start"] == b.start


def test_overlap_is_shared_and_bounded():
    doc = make_doc(2)
    size, overlap = 64, 16
    chunks = chunk(doc, size=size, overlap=overlap)
    check_invariants(doc, chunks, size)
    shared_any = False
    for a, b in zip(chunks, chunks[1:]):
        shared = doc[b.start:b.meta["core_start"]]
        assert count_tokens(shared) <= overlap
        assert b.start > a.start, "overlap never swallows the whole previous chunk"
        if shared.strip():
            shared_any = True
            assert b.start < a.end and shared.strip() in a.text
    assert shared_any


@pytest.mark.parametrize("seed", range(40))
def test_invariants_on_random_documents(seed):
    rng = random.Random(seed)
    doc = make_doc(seed, paragraphs=rng.randint(1, 20))
    size = rng.choice([8, 32, 64, 128, 256, 512])
    overlap = rng.choice([0, size // 10, size // 5])
    check_invariants(doc, chunk(doc, size=size, overlap=overlap), size)


def test_custom_length_fn_and_hard_split():
    def char_tokens(text):  # crude stand-in for a subword tokenizer
        return (len(text) + 3) // 4

    doc = "x" * 1000 + " tail words here."
    chunks = chunk(doc, size=50, length_fn=char_tokens)
    check_invariants(doc, chunks, 50, char_tokens)
    assert len(chunks) > 4


def test_rejects_bad_arguments():
    with pytest.raises(ValueError):
        chunk("text", size=0)
    with pytest.raises(ValueError):
        chunk("text", size=10, overlap=10)
    with pytest.raises(ValueError):
        chunk("text", size=10, overlap=-1)

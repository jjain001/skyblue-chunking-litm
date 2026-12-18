"""Tests for the sentence-based and semantic chunkers. No model download:
the semantic chunker gets a fake embedder. Run: python -m pytest -q tests"""
import random
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chunkers import semantic, sentence                       # noqa: E402
from chunkers.sentences import count_words, sentence_spans    # noqa: E402


def fake_embed(texts):
    """Deterministic unit vectors: sentences with the same first word get the same vector."""
    vecs = []
    for t in texts:
        rng = np.random.default_rng(zlib.crc32(t.split()[0].encode()))
        v = rng.normal(size=16)
        vecs.append(v / np.linalg.norm(v))
    return np.array(vecs)


def semantic_chunk(doc, size=256, overlap=0):
    return semantic.chunk(doc, size=size, overlap=overlap, embed_fn=fake_embed)


CHUNKERS = {"sentence": sentence.chunk, "semantic": semantic_chunk}


def make_doc(seed, paragraphs=12):
    rng = random.Random(seed)
    paras = []
    for p in range(paragraphs):
        if rng.random() < 0.3:
            paras.append(f"## Section {p}")
        sentences = []
        for _ in range(rng.randint(1, 9)):
            words = [f"w{rng.randint(0, 999)}" for _ in range(rng.randint(3, 40))]
            sentences.append("T" + " ".join(words) + rng.choice([".", "?", "!"]))
        paras.append(rng.choice([" ", "\n", "  "]).join(sentences))
    return rng.choice(["", "\n", "  "]) + "\n\n".join(paras) + rng.choice(["", "\n\n", " "])


def check_invariants(doc, chunks, size):
    covered = [False] * len(doc)
    prev_start = -1
    for i, c in enumerate(chunks):
        assert c.text == doc[c.start:c.end], "offsets must reproduce the text exactly"
        assert c.text == c.text.strip() and c.text, "no empty or whitespace-padded chunks"
        assert count_words(c.text) <= size, "chunk exceeds the size limit"
        assert c.start > prev_start, "chunks must be in document order"
        assert c.start <= c.meta["core_start"] < c.end
        assert c.meta["index"] == i
        prev_start = c.start
        covered[c.start:c.end] = [True] * (c.end - c.start)
    missed = [j for j, ch in enumerate(doc) if not ch.isspace() and not covered[j]]
    assert not missed, f"{len(missed)} non-whitespace characters are in no chunk"


def test_sentence_spans_are_exact_and_skip_abbreviations():
    doc = ("We follow Liu et al. (2023) and J. Smith. See Fig. 2 for details, e.g. the curve. "
           "Is it U-shaped? Yes! It is.\n\n## Method\n\nWe chunk the text. Then we test it.")
    got = [doc[s:e] for s, e in sentence_spans(doc)]
    assert got == [
        "We follow Liu et al. (2023) and J. Smith.",
        "See Fig. 2 for details, e.g. the curve.",
        "Is it U-shaped?", "Yes!", "It is.",
        "## Method\n\nWe chunk the text.",          # heading stays with the next sentence
        "Then we test it.",
    ]


@pytest.mark.parametrize("name", CHUNKERS)
def test_empty_short_and_bad_arguments(name):
    chunk = CHUNKERS[name]
    assert chunk("") == [] and chunk("  \n\n \t ") == []
    doc = "A short document. It fits in one chunk."
    chunks = chunk(doc, size=256)
    assert [(c.start, c.end, c.text) for c in chunks] == [(0, len(doc), doc)]
    for size, overlap in [(0, 0), (10, 10), (10, -1)]:
        with pytest.raises(ValueError):
            chunk("text", size=size, overlap=overlap)


def test_sentence_chunks_end_at_sentence_ends():
    sentences = [" ".join(f"S{i}w{j}" for j in range(12)) + "." for i in range(5)]
    doc = " ".join(sentences)
    chunks = sentence.chunk(doc, size=25)            # two 12-word sentences fit, three do not
    assert [c.text for c in chunks] == [" ".join(sentences[0:2]), " ".join(sentences[2:4]), sentences[4]]


def test_sentence_overlap_repeats_whole_sentences():
    sentences = [" ".join(f"S{i}w{j}" for j in range(10)) + "." for i in range(9)]
    doc = " ".join(sentences)
    chunks = sentence.chunk(doc, size=40, overlap=10)   # 30 new words + one 10-word sentence of overlap
    check_invariants(doc, chunks, 40)
    for a, b in zip(chunks, chunks[1:]):
        shared = doc[b.start:b.meta["core_start"]].strip()
        assert shared in sentences and shared in a.text


def test_long_sentence_is_cut_at_words():
    doc = "Start here. " + " ".join(f"w{j}" for j in range(100)) + ". End here."
    for name, chunk in CHUNKERS.items():
        chunks = chunk(doc, size=30)
        check_invariants(doc, chunks, 30)
        assert max(count_words(c.text) for c in chunks) == 30, name


def test_semantic_cuts_at_the_topic_change():
    cats = " ".join(f"Cats sentence number {i} about pets and fur." for i in range(8))
    rockets = " ".join(f"Rockets sentence number {i} about orbits and fuel." for i in range(8))
    doc = cats + " " + rockets
    chunks = semantic_chunk(doc, size=200)           # everything would fit in one 200-word chunk
    assert [c.text for c in chunks] == [cats, rockets]


def test_semantic_size_is_a_maximum():
    doc = " ".join(f"Same topic sentence {i} with seven words." for i in range(60))
    chunks = semantic_chunk(doc, size=50)            # identical vectors: only the size limit cuts
    check_invariants(doc, chunks, 50)
    assert all(count_words(c.text) > 40 for c in chunks[:-1])


@pytest.mark.parametrize("name", CHUNKERS)
@pytest.mark.parametrize("seed", range(40))
def test_invariants_on_random_documents(name, seed):
    rng = random.Random(seed)
    doc = make_doc(seed, paragraphs=rng.randint(1, 20))
    size = rng.choice([8, 32, 64, 128, 256, 512])
    overlap = rng.choice([0, size // 10, size // 5])
    check_invariants(doc, CHUNKERS[name](doc, size=size, overlap=overlap), size)


def test_registered_in_e2_and_structure_uses_recursive():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    import e2_chunk_position as e2
    import e2_size_sweep as sweep
    from chunkers import structure
    assert {"recursive", "sentence", "semantic"} <= set(e2.CHUNKERS)
    assert sweep.SIZES == (128, 256, 512)
    with pytest.raises(ValueError):
        sweep.run(chunkers=["nope"])
    assert e2.CHUNKERS is not None and "fixed" in e2.CHUNKERS      # restored after the error
    doc = "# Title\n\n## A\n\n" + " ".join(f"Word{j} here." for j in range(300))
    chunks = structure.chunk(doc, size=100)
    assert all(doc[c.start:c.end] == c.text and count_words(c.text) <= 100 for c in chunks)

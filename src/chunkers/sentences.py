"""Sentence boundaries with exact character offsets. Shared by the sentence-based
and semantic chunkers. Owner: Guneet (Member 2).

A boundary is (a) a blank line (paragraph break) or (b) ". ", "? " or "! " followed
by a capital letter, digit, quote or bracket. Dots after common abbreviations
("et al.", "e.g.", "Fig.") and after single initials ("J. Smith") are not boundaries.
This is a regular expression, not a trained model: it needs no download and gives
the same cuts on every machine. A heading line ("## Method") is joined to the
sentence after it, so a chunk never ends with a bare heading.
"""
import re

Span = tuple[int, int]

_WORD = re.compile(r"\S+")
_BOUNDARY = re.compile(
    r"(?P<para>\n[ \t]*\n\s*)"
    r"|(?<=[.!?])[\"'\u201d\u2019)\]]*(?P<gap>\s+)(?=[\"'\u201c\u2018(\[]*[A-Z0-9])"
)
_LAST_TOKEN = re.compile(r"(\S+)\.[\"'\u201d\u2019)\]]*$")
_ABBREVIATIONS = {
    "al", "e.g", "i.e", "eg", "ie", "fig", "figs", "eq", "eqs", "sec", "secs", "tab",
    "ref", "refs", "vs", "cf", "resp", "approx", "dr", "mr", "mrs", "ms", "prof", "st",
}


def count_words(text: str) -> int:
    """Chunk size is counted in whitespace-separated words, as in the fixed chunker."""
    return len(_WORD.findall(text))


def _is_abbreviation(doc: str, start: int, end: int) -> bool:
    """True if the text doc[start:end] ends with an abbreviation or a single initial."""
    m = _LAST_TOKEN.search(doc, max(start, end - 24), end)
    if not m:
        return False
    token = m.group(1).lstrip("([\"'").lower()
    return token in _ABBREVIATIONS or (len(token) == 1 and token.isalpha())


def sentence_spans(doc: str) -> list[Span]:
    """(start, end) of every sentence, in order, without surrounding whitespace."""
    cuts, prev = [], 0
    for m in _BOUNDARY.finditer(doc):
        if m.group("para") is None and _is_abbreviation(doc, prev, m.start("gap")):
            continue
        cuts.append((prev, m.end()))
        prev = m.end()
    cuts.append((prev, len(doc)))

    spans: list[Span] = []
    for start, end in cuts:
        while start < end and doc[start].isspace():
            start += 1
        while end > start and doc[end - 1].isspace():
            end -= 1
        if start < end:
            spans.append((start, end))

    # join a heading line to the sentence that follows it
    merged: list[Span] = []
    for start, end in spans:
        if merged and doc[merged[-1][0]] == "#" and "\n" not in doc[merged[-1][0]:merged[-1][1]]:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged

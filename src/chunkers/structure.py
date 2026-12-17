"""Structure-aware chunking: one chunk per "## " section, long sections split further. Owner: Member 3."""
import re
from .base import Chunk
from . import fixed, recursive


def _split_long(text, size, overlap):
    """Split one long section. Use recursive if it is implemented, else fixed."""
    try:
        return recursive.chunk(text, size=size, overlap=overlap)
    except NotImplementedError:      # the stub on main imports fine but raises when called
        return fixed.chunk(text, size=size, overlap=overlap)


def chunk(doc: str, size: int = 256, overlap: int = 0) -> list[Chunk]:
    # 1. A section starts at each "## " line; position 0 covers the "# Title" part.
    starts = [m.start() for m in re.finditer(r"^## ", doc, flags=re.MULTILINE)]
    if not starts or starts[0] != 0:
        starts = [0] + starts
    ends = starts[1:] + [len(doc)]   # each section ends where the next one starts

    chunks = []
    for start, end in zip(starts, ends):
        text = doc[start:end].rstrip()   # only trims the end, so start stays correct
        if not text:
            continue
        # 2. Section name = first line without the leading "#" marks.
        name = text.split("\n")[0].lstrip("#").strip()

        # 3. Short section: one chunk. Long section: split it.
        if len(text.split()) <= size:
            pieces = [Chunk(text, 0, len(text))]
        else:
            pieces = _split_long(text, size, overlap)

        # 4. Pieces are positioned inside the section; add start to get doc positions.
        for p in pieces:
            chunks.append(Chunk(p.text, start + p.start, start + p.end, {"section": name}))
    return chunks

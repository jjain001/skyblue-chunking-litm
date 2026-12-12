"""Build a fixed-budget context with the evidence chunk at start / middle / end."""


def _tokens(text):
    return int(len(text.split()) * 1.3)   # rough estimate: 1 word ~ 1.3 tokens


def build_context(chunks, evidence_idx, position, budget=2000):
    evidence = chunks[evidence_idx]
    others = [c for i, c in enumerate(chunks) if i != evidence_idx]

    selected, used = [], _tokens(evidence.text)
    for c in others:                       # distractors, in the order given
        t = _tokens(c.text)
        if used + t > budget:
            break
        selected.append(c)
        used += t

    slot = {"start": 0, "middle": len(selected) // 2, "end": len(selected)}[position]
    selected.insert(slot, evidence)

    return "\n\n".join(f"Document [{i + 1}] {c.text}" for i, c in enumerate(selected))

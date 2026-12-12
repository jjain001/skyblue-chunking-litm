"""E1: replicate the Lost in the Middle U-shape on Qwen2.5-3B with the paper's NQ-Open data.
Output: results/e1_litm.csv  (position, n, accuracy). Saves after each position and resumes."""
import gzip, json, os, sys
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from generator import generate

try:
    from eval import score                 # Member 4's version, once merged
    score("x", ["x"])
except Exception:                          # temporary stand-in (LitM metric)
    def score(answer, golds):
        a = answer.lower()
        return {"acc": int(any(g.lower() in a for g in golds))}

DATA = "/kaggle/working/litm/qa_data/20_total_documents"
# (label in results, file's gold_at, use documents?)
SETTINGS = [("1", 0, True), ("5", 4, True), ("10", 9, True),
            ("15", 14, True), ("20", 19, True), ("closed-book", 0, False)]


def load(gold_at, n):
    path = f"{DATA}/nq-open-20_total_documents_gold_at_{gold_at}.jsonl.gz"
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for _, line in zip(range(n), f)]


def format_docs(ctxs):
    return "\n\n".join(f"Document [{i + 1}](Title: {d['title']}) {d['text']}"
                       for i, d in enumerate(ctxs))


def run(n=200, out="results/e1_litm.csv"):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    rows = pd.read_csv(out, dtype={"position": str}).to_dict("records") if os.path.exists(out) else []
    done = {r["position"] for r in rows}

    for label, gold_at, use_docs in SETTINGS:
        if label in done:                  # finished in an earlier run, skip
            print(f"{label}: already done", flush=True)
            continue
        accs = []
        for j, ex in enumerate(load(gold_at, n)):
            ctx = format_docs(ex["ctxs"]) if use_docs else ""
            answer = generate(ex["question"], ctx, max_new_tokens=32)
            accs.append(score(answer, ex["answers"])["acc"])
            if j % 25 == 0:
                print(f"  {label}: {j}/{n}", flush=True)
        rows.append({"position": label, "n": len(accs), "accuracy": round(sum(accs) / len(accs), 4)})
        pd.DataFrame(rows).to_csv(out, index=False)   # save after every position
        print(f"{label}: {rows[-1]['accuracy']:.3f}", flush=True)

    return pd.DataFrame(rows)


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 200)

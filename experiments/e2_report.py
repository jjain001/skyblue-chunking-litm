"""E2 table and chart for the report. Owner: Harsh (Member 4). No model needed.

Combines the three E2 result files (two chunkers each) and writes:
  results/e2_qasper_all.csv   all 1,800 answers: 6 chunkers x 3 positions x 100 questions
  results/e2_table.csv        accuracy and F1 per chunker x position, plus the gap
  results/e2_accuracy.png     accuracy by evidence position, one line per chunker

Usage: python experiments/e2_report.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RESULTS = os.path.join(HERE, "..", "results")

from e2_chunk_position import CHUNKERS, POSITIONS, summarize   # noqa: E402

PARTS = ["e2_qasper.csv", "e2_qasper_part2.csv", "e2_qasper_part3.csv"]

# One fixed colour and marker per chunker. The marker shape keeps the lines
# apart in a black-and-white print as well.
STYLE = {
    "fixed": ("#257de0", "o"),
    "fixed_overlap": ("#f47230", "s"),
    "recursive": ("#00b894", "^"),
    "sentence": ("#f2a600", "D"),
    "semantic": ("#ee7fac", "v"),
    "structure": ("#008a17", "P"),
}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def combine() -> pd.DataFrame:
    """Join the result files; stop if a setting is missing or used other questions."""
    df = pd.concat([pd.read_csv(os.path.join(RESULTS, f)) for f in PARTS], ignore_index=True)
    questions = set(df["id"])
    for name in CHUNKERS:
        for position in POSITIONS:
            ids = df[(df["strategy"] == name) & (df["position"] == position)]["id"]
            assert len(ids) == len(questions) and set(ids) == questions, f"{name} {position}: incomplete"
    return df


def table(df: pd.DataFrame) -> pd.DataFrame:
    """Accuracy (main metric, as in E1) and F1, in the order of CHUNKERS."""
    parts = [summarize(df, m).droplevel("size").add_prefix(f"{m}_") for m in ("acc", "f1")]
    return pd.concat(parts, axis=1).loc[list(CHUNKERS)]


def plot(t: pd.DataFrame, out: str):
    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(POSITIONS))
    for name, (color, marker) in STYLE.items():
        y = [100 * t.loc[name, f"acc_{p}"] for p in POSITIONS]
        ax.plot(x, y, color=color, marker=marker, lw=2, ms=11 if marker == "P" else 9,
                mec="white", mew=1.2, solid_capstyle="round")
    # Name the lines at both ends. Lines that end on the same value share one label,
    # because their markers cover each other.
    for i, position, dx, align in ((0, "start", -11, "right"), (len(POSITIONS) - 1, "end", 11, "left")):
        names = {}
        for name in STYLE:
            names.setdefault(round(100 * t.loc[name, f"acc_{position}"], 1), []).append(name)
        for value, tied in names.items():
            ax.annotate(", ".join(tied), (i, value), xytext=(dx, 0), textcoords="offset points",
                        ha=align, va="center", color=INK, fontsize=10,
                        bbox=dict(fc="white", ec="none", pad=1.5))   # keeps gridlines out of the text
    ax.set_xticks(list(x), [p.capitalize() for p in POSITIONS])
    ax.set_xlim(-0.6, 2.95)
    ax.set_ylim(24, 42)
    ax.set_xlabel("Position of the evidence chunk in the context", color=INK)
    ax.set_ylabel("Accuracy (%)", color=INK)
    ax.set_title("E2: Accuracy by evidence position and chunking strategy", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, length=0)
    fig.text(0.5, 0.012, "Qwen2.5-3B on QASPER, 100 questions per point, 200-word chunks. The y-axis starts at 24%.\n"
             "Differences between positions of up to about 7 points are within sampling noise.",
             ha="center", color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    df = combine()
    df.to_csv(os.path.join(RESULTS, "e2_qasper_all.csv"), index=False)
    t = table(df)
    t.to_csv(os.path.join(RESULTS, "e2_table.csv"))
    plot(t, os.path.join(RESULTS, "e2_accuracy.png"))
    print(len(df), "rows")
    print(t.to_string())

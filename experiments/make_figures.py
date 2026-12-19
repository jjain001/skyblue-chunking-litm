"""Figures 3 and 4 of the report, from the results CSVs. Owner: Jayesh (M1).
Figure 1 (results/e1_litm.png) comes from the E1 notebook and Figure 2
(results/e2_accuracy.png) from e2_report.py.

    results/e2c_size_sweep.png   recursive chunker at 128 / 200 / 256 / 512 words
    results/e3_fixes.png         four ordering variants with 95% bootstrap intervals

Run after bootstrap_ci.py: python experiments/make_figures.py   (CPU only)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})


def size_sweep():
    sweep = pd.read_csv(os.path.join(RES, "e2_size_sweep.csv"))
    e2 = pd.read_csv(os.path.join(RES, "e2_qasper_all.csv"))
    df = pd.concat([sweep, e2[e2.strategy == "recursive"]])          # 200 words comes from E2
    acc = df.pivot_table(index="size", columns="position", values="acc", aggfunc="mean")[["start", "middle", "end"]] * 100
    colors = {128: "#9ecae1", 200: "#4a98d0", 256: "#1f5fa8", 512: "#08203f"}
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    for size, row in acc.iterrows():
        ax.plot([0, 1, 2], row.values, marker="o", ms=7, lw=2.5, color=colors[size],
                ls="--" if size == 200 else "-", label=f"{size} words" + (" (from E2)" if size == 200 else ""))
    ax.set_xticks([0, 1, 2], ["Start", "Middle", "End"])
    ax.set_xlim(-0.15, 2.15)
    ax.set_ylim(24, 42)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Position of the evidence chunk in the context")
    ax.set_title("E2c: Recursive chunker at four chunk sizes")
    ax.grid(axis="y", color="#e5e5e5")
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=10)
    fig.text(0.5, 0.005, "Qwen2.5-3B on QASPER, 100 questions per point. The y-axis starts at 24%; "
             "differences of up to ~7 points are within noise.", ha="center", fontsize=8.5, color="#666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(RES, "e2c_size_sweep.png"))


def e3_fixes():
    ci = pd.read_csv(os.path.join(RES, "ci_e3.csv")).set_index("stat")
    order = [("default", "Default"), ("edge_order", "Edge ordering"),
             ("query_both_ends", "Question at\nboth ends"), ("combined", "Combined")]
    value = [ci.loc[k, "value"] * 100 for k, _ in order]
    low = [v - ci.loc[k, "ci_low"] * 100 for v, (k, _) in zip(value, order)]
    high = [ci.loc[k, "ci_high"] * 100 - v for v, (k, _) in zip(value, order)]
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    ax.bar(range(4), value, yerr=[low, high], capsize=6, width=0.6,
           color=["#4d4d4d"] + ["#9ecae1"] * 3, error_kw={"ecolor": "#333", "lw": 1.2})
    for i, v in enumerate(value):
        ax.text(i, v / 2, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=13, fontweight="bold")
    ax.axhline(value[0], ls="--", color="#4d4d4d", lw=1)
    ax.set_xticks(range(4), [label for _, label in order])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 45)
    ax.set_title("E3: Ordering fixes, evidence in the middle")
    ax.grid(axis="y", color="#e5e5e5")
    ax.set_axisbelow(True)
    fig.text(0.5, 0.005, "Qwen2.5-3B on QASPER, 100 questions, fixed 200-word chunks. "
             "Whiskers: 95% bootstrap intervals.", ha="center", fontsize=9, color="#666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(RES, "e3_fixes.png"))


if __name__ == "__main__":
    size_sweep()
    e3_fixes()
    print("wrote results/e2c_size_sweep.png and results/e3_fixes.png")

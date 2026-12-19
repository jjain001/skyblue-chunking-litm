"""95% confidence intervals for every results table (E1, E2, E2c size sweep, E3). Owner: Jayesh (M1).

E2, E2c and E3 store one row per question, and every setting uses the same questions
(seed 42). So the bootstrap is paired: each resample draws question ids with
replacement and recomputes every setting on that same draw. This keeps the
comparison between settings fair and gives tighter intervals for differences.

E1 stores only accuracy per position (n = 200 each), so it gets a Wilson interval
per accuracy and a normal-approximation interval for the middle dip,
(position 1 + position 20) / 2 - position 10
(treating positions as independent, which is conservative).

Outputs:
    results/ci_e1.csv        accuracy per position + gap, with 95% CI
    results/ci_e2.csv        accuracy per chunker x position, and each chunker's middle dip
    results/ci_e2_overall.csv each chunker averaged over positions, and its difference from fixed
    results/ci_e2_size.csv   the same for the size sweep (recursive, 128/256/512)
    results/ci_e3.csv        accuracy and token F1 per variant, and each difference from default

Run: python experiments/bootstrap_ci.py   (CPU only, under a minute)
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
B = 10_000          # bootstrap resamples
SEED = 42
POSITIONS = ["start", "middle", "end"]


def wilson(p, n, z=1.96):
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def ci_e1():
    df = pd.read_csv(os.path.join(RES, "e1_litm.csv"), dtype={"position": str})
    rows = []
    for _, r in df.iterrows():
        lo, hi = wilson(r.accuracy, r.n)
        rows.append({"setting": r.position, "n": r.n, "acc": r.accuracy, "ci_low": lo, "ci_high": hi})
    acc = df.set_index("position").accuracy
    n = int(df.n.iloc[0])
    dip = (acc["1"] + acc["20"]) / 2 - acc["10"]
    var = lambda p: p * (1 - p) / n
    se = np.sqrt(var(acc["1"]) / 4 + var(acc["20"]) / 4 + var(acc["10"]))
    gap = dip
    rows.append({"setting": "middle dip: (pos 1 + pos 20) / 2 - pos 10", "n": n, "acc": gap,
                 "ci_low": gap - 1.96 * se, "ci_high": gap + 1.96 * se})
    return pd.DataFrame(rows)


def paired_matrix(df, group_cols, value="acc"):
    """Wide table: one row per question id, one column per setting (tuple of group_cols)."""
    return df.pivot_table(index="id", columns=group_cols, values=value, aggfunc="mean").dropna()


def bootstrap(wide, stat_fn, rng):
    """stat_fn(wide_like) -> pd.Series of statistics. Returns point, low, high per statistic."""
    point = stat_fn(wide)
    values = wide.to_numpy()
    draws = []
    for _ in range(B):
        idx = rng.integers(0, len(values), len(values))
        draws.append(stat_fn(pd.DataFrame(values[idx], columns=wide.columns)).to_numpy())
    draws = np.array(draws)
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return pd.DataFrame({"stat": point.index, "value": point.to_numpy(), "ci_low": lo, "ci_high": hi})


def position_stats(wide):
    """Accuracy of every (strategy, size, position) column, plus each group's middle dip.

    The dip is (start + end) / 2 - middle: positive when the middle is worse than the
    ends (the Lost in the Middle shape), negative when it is better. A signed measure is
    used because best-minus-worst is never below zero, so its interval could never
    include zero even when there is no position effect at all."""
    means = wide.mean()
    out = {}
    for key, value in means.items():
        out[" | ".join(map(str, key))] = value
    groups = means.groupby(level=list(range(means.index.nlevels - 1)))
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        g = g.droplevel(list(range(g.index.nlevels - 1)))
        out[" | ".join(map(str, key)) + " | middle dip"] = (g["start"] + g["end"]) / 2 - g["middle"]
    return pd.Series(out)


def ci_e2(path, cols):
    df = pd.read_csv(path)
    wide = paired_matrix(df, cols + ["position"])
    wide = wide.reindex(columns=sorted(wide.columns, key=lambda c: (c[:-1], POSITIONS.index(c[-1]))))
    out = bootstrap(wide, position_stats, np.random.default_rng(SEED))
    out.insert(1, "n_questions", len(wide))
    return out


def overall_vs_fixed(wide):
    """Each chunker's accuracy averaged over the three positions, and its difference from fixed."""
    overall = wide.T.groupby(level=0).mean().T.mean()
    out = {f"{k} | overall": v for k, v in overall.items()}
    out.update({f"{k} - fixed | overall": v - overall["fixed"] for k, v in overall.items() if k != "fixed"})
    return pd.Series(out)


def ci_e2_overall():
    df = pd.read_csv(os.path.join(RES, "e2_qasper_all.csv"))
    wide = paired_matrix(df, ["strategy", "position"])
    out = bootstrap(wide, overall_vs_fixed, np.random.default_rng(SEED))
    out.insert(1, "n_questions", len(wide))
    return out


def ci_e3():
    df = pd.read_csv(os.path.join(RES, "e3_qasper.csv"))
    outs = []
    for value, prefix in [("acc", ""), ("f1", "f1: ")]:
        wide = paired_matrix(df, ["variant"], value)

        def stats(w):
            m = w.mean()
            s = {f"{prefix}{v}": m[v] for v in w.columns}
            s.update({f"{prefix}{v} - default": m[v] - m["default"] for v in w.columns if v != "default"})
            return pd.Series(s)

        out = bootstrap(wide, stats, np.random.default_rng(SEED))
        out.insert(1, "n_questions", len(wide))
        outs.append(out)
    return pd.concat(outs, ignore_index=True)


def main():
    tables = {
        "ci_e1.csv": ci_e1(),
        "ci_e2.csv": ci_e2(os.path.join(RES, "e2_qasper_all.csv"), ["strategy"]),
        "ci_e2_overall.csv": ci_e2_overall(),
        "ci_e2_size.csv": ci_e2(os.path.join(RES, "e2_size_sweep.csv"), ["strategy", "size"]),
        "ci_e3.csv": ci_e3(),
    }
    for name, table in tables.items():
        table = table.round(4)
        table.to_csv(os.path.join(RES, name), index=False)
        print(f"\n== {name}\n{table.to_string(index=False)}")


if __name__ == "__main__":
    main()

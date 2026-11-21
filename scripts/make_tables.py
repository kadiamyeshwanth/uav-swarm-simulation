"""Build the results tables from raw evaluation CSVs (mean ± 95% CI).

    python scripts/make_tables.py                      # outputs/eval/main → results/tables
    python scripts/make_tables.py --eval outputs/eval/parity --name parity

For every (swarm size, method): mean and 95% CI half-width (Student t over
episodes; for learned methods the episodes of all training seeds are pooled,
and the across-seed std of the per-seed means is reported separately). Also a
significance table vs the lawnmower baseline: Welch t-test and Mann–Whitney U
on time-to-all-rescued, Holm-corrected across all comparisons.

Writes <out>/<name>_summary.csv, <name>_table.md, <name>_table.tex,
<name>_tests.csv and <name>_seed_spread.csv.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from swarmsar import paths  # noqa: E402

METRICS = [
    ("rescue_success_rate", "Rescue success", 1.0, "{:.3f}"),
    ("first_response_time_s", "First response (s)", 1.0, "{:.1f}"),
    ("time_to_all_rescued_s", "Time to all rescued (s)", 1.0, "{:.1f}"),
    ("coverage_pct", "Coverage (%)", 1.0, "{:.1f}"),
    ("collisions", "Collisions / ep", 1.0, "{:.2f}"),
    ("energy_wh", "Energy (Wh)", 1.0, "{:.1f}"),
    ("delegation_events", "Delegations / ep", 1.0, "{:.2f}"),
]
# Table rows are grouped by swarm size, or by scenario when the evaluation has a
# "scenario" column (configs/eval_scenarios.yaml).
GROUP = "n_drones"
GROUP_LABEL = {"n_drones": "Drones", "scenario": "Scenario"}
GROUP_TEX = {"n_drones": "$N$", "scenario": "Scenario"}
METHOD_ORDER = ["random", "star_sweep", "lawnmower", "greedy", "mha_ppo", "gnn_ppo", "gnn_ppo_nocomm"]


def mean_ci(x) -> tuple:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return math.nan, math.nan, 0
    if len(x) == 1:
        return float(x[0]), math.nan, 1
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return float(x.mean()), float(h), len(x)


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (n, method), g in df.groupby([GROUP, "method"]):
        row = {GROUP: n, "method": method, "episodes": len(g),
               "train_seeds": g["train_seed"].nunique() if g["train_seed"].notna().any() else 0}
        for key, _, _, _ in METRICS:
            m, h, k = mean_ci(g[key])
            row[f"{key}_mean"], row[f"{key}_ci95"], row[f"{key}_n"] = m, h, k
        row["collision_free_episode_rate"] = 1.0 - g["collision_episode"].mean()
        row["collisions_per_1000_drone_steps"] = 1000.0 * g["collisions"].sum() / g["drone_steps"].sum()
        row["all_rescued_censored_frac"] = g["all_rescued_censored"].mean()
        rows.append(row)
    s = pd.DataFrame(rows)
    s["_o"] = s["method"].map({m: i for i, m in enumerate(METHOD_ORDER)}).fillna(99)
    return s.sort_values([GROUP, "_o", "method"]).drop(columns="_o")


def fmt(m, h, f) -> str:
    if m != m:
        return "–"
    return f.format(m) + ("" if h != h else " ± " + f.format(h))


def to_markdown(s: pd.DataFrame) -> str:
    cols = [GROUP_LABEL[GROUP], "Method"] + [lab for _, lab, _, _ in METRICS] + ["Collision-free eps", "Censored"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in s.iterrows():
        cells = [str(r[GROUP]), r["method"]]
        cells += [fmt(r[f"{k}_mean"], r[f"{k}_ci95"], f) for k, _, _, f in METRICS]
        cells += [f"{r['collision_free_episode_rate']:.2f}", f"{r['all_rescued_censored_frac']:.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def to_latex(s: pd.DataFrame) -> str:
    keys = [m for m in METRICS if m[0] != "delegation_events"]
    head = " & ".join([GROUP_TEX[GROUP], "Method"] + [lab.replace("%", r"\%") for _, lab, _, _ in keys]) + r" \\"
    out = [r"\begin{tabular}{ll" + "r" * len(keys) + "}", r"\toprule", head, r"\midrule"]
    last_n = None
    for _, r in s.iterrows():
        if last_n is not None and r[GROUP] != last_n:
            out.append(r"\midrule")
        last_n = r[GROUP]
        cells = [str(r[GROUP]), r["method"].replace("_", r"\_")]
        cells += [fmt(r[f"{k}_mean"], r[f"{k}_ci95"], f).replace("±", r"$\pm$") for k, _, _, f in keys]
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def tests_vs(df: pd.DataFrame, ref: str = "lawnmower", key: str = "time_to_all_rescued_s") -> pd.DataFrame:
    rows = []
    for n, g in df.groupby(GROUP):
        base = g[g["method"] == ref][key].dropna().values
        if len(base) < 2:
            continue
        for method, h in g.groupby("method"):
            if method == ref:
                continue
            x = h[key].dropna().values
            if len(x) < 2:
                continue
            t = stats.ttest_ind(x, base, equal_var=False)
            u = stats.mannwhitneyu(x, base, alternative="two-sided")
            pooled = math.sqrt((x.var(ddof=1) + base.var(ddof=1)) / 2) or math.nan
            rows.append({GROUP: n, "method": method, "reference": ref, "metric": key,
                         "mean": x.mean(), "ref_mean": base.mean(), "diff": x.mean() - base.mean(),
                         "cohens_d": (x.mean() - base.mean()) / pooled,
                         "shapiro_p": stats.shapiro(x).pvalue if len(x) >= 3 else math.nan,
                         "welch_p": t.pvalue, "mannwhitney_p": u.pvalue})
    t = pd.DataFrame(rows)
    if len(t):
        t["welch_p_holm"] = holm(t["welch_p"].values)
        t["mannwhitney_p_holm"] = holm(t["mannwhitney_p"].values)
    return t


def seed_spread(df: pd.DataFrame) -> pd.DataFrame:
    learned = df[df["checkpoint"].fillna("").astype(str) != ""]
    if learned.empty:
        return pd.DataFrame()
    per_seed = learned.groupby([GROUP, "method", "train_seed"])[
        ["rescue_success_rate", "time_to_all_rescued_s", "coverage_pct"]].mean().reset_index()
    return per_seed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval", default="outputs/eval/main")
    ap.add_argument("--name", default="main")
    ap.add_argument("--out", default="results/tables")
    args = ap.parse_args()
    src = paths.REPO_ROOT / args.eval / "episodes.csv"
    out = paths.REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(src)
    global GROUP
    GROUP = "scenario" if "scenario" in df.columns else "n_drones"
    s = summarise(df)
    s.to_csv(out / f"{args.name}_summary.csv", index=False)
    md = (f"Source: `{args.eval}/episodes.csv` ({len(df)} episodes). Mean ± 95% CI (t) over episodes; "
          f"learned methods pool all training seeds.\n\n" + to_markdown(s))
    (out / f"{args.name}_table.md").write_text(md, encoding="utf-8")
    (out / f"{args.name}_table.tex").write_text(to_latex(s), encoding="utf-8")
    tests_vs(df).to_csv(out / f"{args.name}_tests.csv", index=False)
    seed_spread(df).to_csv(out / f"{args.name}_seed_spread.csv", index=False)
    print(md)
    print(f"[tables] wrote {out}/{args.name}_*")


if __name__ == "__main__":
    main()

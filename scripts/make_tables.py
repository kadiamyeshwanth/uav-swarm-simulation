"""Build the results tables from raw evaluation CSVs (mean ± 95% CI).

    python scripts/make_tables.py                      # outputs/eval/main → results/tables
    python scripts/make_tables.py --eval outputs/eval/parity --name parity

For every (swarm size, method): mean and 95% CI half-width (Student t) over
episode seeds, after averaging the training seeds of a learned method per
episode. Tests vs the lawnmower baseline are paired by episode seed (bootstrap
CI of the difference, Wilcoxon signed-rank, Holm-corrected over the table).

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
NOTE = (
    "Speeds: learned policies, random and tuned lawnmower/greedy may command up to 15 m/s (tuned settings: "
    "configs/baseline_params*.yaml); star_sweep is DisasterEnv's scripted 12 m/s patrol and is not tuned. "
    "Time to all rescued counts 300 s for unfinished episodes (Censored column).\n")
NOTE_NOCOMM = (
    "gnn_ppo_nocomm is trained and evaluated without any inter-drone messages, which also removes the scripted "
    "rescue broadcasts, coverage-map sharing and battery hand-overs.\n")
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
    ep = per_episode(df)
    for (n, method), g in df.groupby([GROUP, "method"]):
        e = ep[(ep[GROUP] == n) & (ep["method"] == method)]
        row = {GROUP: n, "method": method, "episodes": len(e), "runs": len(g),
               "train_seeds": g["train_seed"].nunique() if g["train_seed"].notna().any() else 0}
        for key, _, _, _ in METRICS:
            m, h, k = mean_ci(e[key])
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


def per_episode(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (group, method, episode seed): training seeds of a learned method share
    the same episodes, so they are averaged, never counted as independent samples."""
    num = [c for c in df.select_dtypes("number").columns if c not in (GROUP, "seed", "train_seed")]
    return df.groupby([GROUP, "method", "seed"])[num].mean().reset_index()


def tests_vs(df: pd.DataFrame, ref: str = "lawnmower", key: str = "time_to_all_rescued_s") -> pd.DataFrame:
    """Paired (same episode seed) differences to `ref`: bootstrap 95% CI, Wilcoxon, Holm over the table."""
    e = per_episode(df)
    rng = np.random.default_rng(0)
    rows = []
    for n, g in e.groupby(GROUP):
        p = g.pivot(index="seed", columns="method", values=key)
        if ref not in p:
            continue
        for method in p.columns.drop(ref):
            d = (p[method] - p[ref]).dropna().to_numpy()
            if len(d) < 2:
                continue
            bs = rng.choice(d, (10000, len(d))).mean(axis=1)
            rows.append({GROUP: n, "method": method, "reference": ref, "metric": key, "n_pairs": len(d),
                         "mean": p[method].mean(), "ref_mean": p[ref].mean(), "diff": d.mean(),
                         "diff_lo": np.percentile(bs, 2.5), "diff_hi": np.percentile(bs, 97.5),
                         "wilcoxon_p": stats.wilcoxon(d).pvalue if np.any(d) else 1.0})
    t = pd.DataFrame(rows)
    if len(t):
        t["wilcoxon_p_holm"] = holm(t["wilcoxon_p"].values)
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
    if "horizon_time_s" in df:      # info_model "received": same slots, honest labels
        df = df.rename(columns={"horizon_time_s": "time_to_all_rescued_s",
                                "detection_to_confirmation_s": "first_response_time_s"})
        METRICS[1] = ("first_response_time_s", "Detection to confirmation (s)", 1.0, "{:.1f}")
        METRICS[2] = ("time_to_all_rescued_s", "Horizon-penalised time (s)", 1.0, "{:.1f}")
    global GROUP
    GROUP = "scenario" if "scenario" in df.columns else "n_drones"
    s = summarise(df)
    s.to_csv(out / f"{args.name}_summary.csv", index=False)
    md = (f"Source: `{args.eval}/episodes.csv` ({len(df)} episodes). Mean ± 95% CI (t) over episode seeds; "
          f"the training seeds of a learned method are averaged per episode, not counted as extra samples.\n\n"
          + to_markdown(s) + "\n" + NOTE + (NOTE_NOCOMM if (df["method"] == "gnn_ppo_nocomm").any() else ""))
    (out / f"{args.name}_table.md").write_text(md, encoding="utf-8")
    (out / f"{args.name}_table.tex").write_text(to_latex(s), encoding="utf-8")
    tests_vs(df).to_csv(out / f"{args.name}_tests.csv", index=False)
    seed_spread(df).to_csv(out / f"{args.name}_seed_spread.csv", index=False)
    print(md)
    print(f"[tables] wrote {out}/{args.name}_*")


if __name__ == "__main__":
    main()

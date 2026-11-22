"""Pre-written final analysis of the leak-free mode (configs/RETRAIN_PROTOCOL.md section 5).

    python scripts/analyse_final.py     # outputs/eval/received_{main,parity,area} -> results/received/

Primary: GNN-PPO and MHA-PPO vs tuned lawnmower, horizon-penalised time, paired by episode seed, training seeds
averaged per episode, Wilcoxon signed-rank, Holm over the 2 x 3 sizes x 3 setups = 18 tests. Written before the
final evaluation ran; anything else in the tables is exploratory.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_tables as mt  # noqa: E402

from swarmsar import paths  # noqa: E402

KEY = "horizon_time_s"
SETUPS, SIZES, PPO = ("main", "parity", "area"), (3, 5, 10), ("gnn_ppo", "mha_ppo")


def analyse(frames: dict) -> tuple:
    rng = np.random.default_rng(0)
    rows, seeds = [], []
    for setup in SETUPS:
        d = frames[setup]
        e = mt.per_episode(d)
        for n in SIZES:
            p = e[e["n_drones"] == n].pivot(index="seed", columns="method", values=KEY)
            c = e[e["n_drones"] == n].pivot(index="seed", columns="method", values="all_rescued_censored").mean()
            for m in PPO:
                x = (p[m] - p["lawnmower"]).dropna().to_numpy()
                bs = rng.choice(x, (10000, len(x))).mean(axis=1)
                rows.append({"setup": setup, "n_drones": n, "method": m, "n_pairs": len(x), "mean": p[m].mean(),
                             "median": p[m].median(), "lawnmower_mean": p["lawnmower"].mean(),
                             "lawnmower_median": p["lawnmower"].median(), "diff": x.mean(),
                             "diff_lo": np.percentile(bs, 2.5), "diff_hi": np.percentile(bs, 97.5),
                             "episodes_faster": int((x < 0).sum()), "unfinished": c[m],
                             "lawnmower_unfinished": c["lawnmower"],
                             "wilcoxon_p": stats.wilcoxon(x).pvalue if np.any(x) else 1.0})
            ps = d[(d["n_drones"] == n) & d["method"].isin(PPO)].groupby(["method", "train_seed"])[KEY].mean()
            seeds.append(ps.rename(f"{setup}_{n}"))
    t = pd.DataFrame(rows)
    t["wilcoxon_p_holm18"] = mt.holm(t["wilcoxon_p"].values)
    return t, pd.concat(seeds, axis=1)


def main() -> None:
    frames = {s: pd.read_csv(paths.REPO_ROOT / "outputs" / "eval" / f"received_{s}" / "episodes.csv") for s in SETUPS}
    for s, d in frames.items():
        if sorted(d["seed"].unique()) != list(range(11000, 11030)):
            raise SystemExit(f"{s}: not the 30 final seeds")
    t, per_seed = analyse(frames)
    out = paths.REPO_ROOT / "results" / "received"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "primary_tests.csv", index=False)
    per_seed.to_csv(out / "per_training_seed_means.csv")
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

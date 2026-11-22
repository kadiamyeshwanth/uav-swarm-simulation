"""Build the paper figures from raw logs.

    python scripts/make_figures.py          # → results/figures/*.pdf and *.png

* learning_curves  — success rate, time-to-all-rescued and episode return vs
  env steps for every training config (mean over seeds, band = min–max over seeds),
  from outputs/train/<config>_s<seed>/progress.csv.
* eval_<name>      — mean ± 95% CI per method and swarm size for the main metrics,
  from outputs/eval/<name>/episodes.csv.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_tables import METHOD_ORDER, mean_ci, per_episode  # noqa: E402
from swarmsar import paths  # noqa: E402

# Validated categorical palette (fixed order, colour follows the method)
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
COLOR = {m: PALETTE[i] for i, m in enumerate(METHOD_ORDER)}
LABEL = {"random": "Random", "star_sweep": "Star sweep (DisasterEnv)", "lawnmower": "Lawnmower",
         "greedy": "Greedy nearest-unseen", "mha_ppo": "MHA-PPO", "gnn_ppo": "GNN-PPO",
         "gnn_ppo_nocomm": "GNN-PPO, no comms"}
INK, MUTED, GRID = "#2b2b2a", "#6b6a64", "#e4e3de"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2.0, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def save(fig, out: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"[figures] {out / name}.pdf")


def learning_curves(train_dir: Path, out: Path, smooth: int = 20) -> None:
    runs = {}
    for d in sorted(train_dir.iterdir()):
        m = re.fullmatch(r"(.+)_s(\d+)", d.name)
        if not m or not (d / "progress.csv").exists():
            continue
        df = pd.read_csv(d / "progress.csv")
        if len(df) < 3:
            continue
        runs.setdefault(m.group(1), []).append(df)
    if not runs:
        print("[figures] no training runs found")
        return
    panels = [("success_rate_mean50", "Rescue success rate"),
              ("time_to_all_mean50", "Time to all rescued (s)"),
              ("ep_return_mean50", "Episode return (per drone)")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0))
    for name, dfs in sorted(runs.items(), key=lambda kv: METHOD_ORDER.index(kv[0]) if kv[0] in METHOD_ORDER else 99):
        steps = np.linspace(0, min(df["env_steps"].max() for df in dfs), 200)
        for ax, (key, _title) in zip(axes, panels, strict=True):
            ys = []
            for df in dfs:
                y = df[key].rolling(smooth, min_periods=1).mean()
                ys.append(np.interp(steps, df["env_steps"], y))
            ys = np.array(ys)
            c = COLOR.get(name, MUTED)
            ax.fill_between(steps / 1e6, ys.min(0), ys.max(0), color=c, alpha=0.15, linewidth=0)
            ax.plot(steps / 1e6, ys.mean(0), color=c, label=f"{LABEL.get(name, name)} ({len(dfs)} seeds)")
    for ax, (_, title) in zip(axes, panels, strict=True):
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Env steps (millions)")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Training in FastEnv (5 drones): mean over seeds, band = min–max", fontsize=10, color=INK, x=0.01,
                 ha="left")
    fig.tight_layout()
    save(fig, out, "learning_curves")


def eval_figure(csv: Path, out: Path, name: str) -> None:
    df = per_episode(pd.read_csv(csv))   # training seeds averaged per episode
    metrics = [("time_to_all_rescued_s", "Time to all rescued (s, censored at 300)"),
               ("rescue_success_rate", "Rescue success rate"),
               ("coverage_pct", "Coverage at episode end (%)"),
               ("energy_wh", "Energy used (Wh)")]
    methods = [m for m in METHOD_ORDER if m in set(df["method"])] + \
              sorted(set(df["method"]) - set(METHOD_ORDER))
    sizes = sorted(df["n_drones"].unique())
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.0 * len(metrics), 3.2))
    width = 0.8 / len(methods)
    for ax, (key, title) in zip(axes, metrics, strict=True):
        for k, m in enumerate(methods):
            xs, ys, hs = [], [], []
            for j, n in enumerate(sizes):
                mu, h, cnt = mean_ci(df[(df["method"] == m) & (df["n_drones"] == n)][key])
                if cnt:
                    xs.append(j - 0.4 + width * (k + 0.5))
                    ys.append(mu)
                    hs.append(0 if h != h else h)
            ax.errorbar(xs, ys, yerr=hs, fmt="o", ms=5, color=COLOR.get(m, MUTED), ecolor=COLOR.get(m, MUTED),
                        elinewidth=1.5, capsize=0, label=LABEL.get(m, m), markeredgecolor="white",
                        markeredgewidth=0.8)
        ax.set_xticks(range(len(sizes)))
        ax.set_xticklabels([f"{n} drones" for n in sizes])
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(methods), 7), fontsize=8,
               bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(f"FastEnv evaluation ({name}): mean ± 95% CI over episode seeds", fontsize=10, color=INK, x=0.01,
                 ha="left")
    fig.tight_layout()
    save(fig, out, f"eval_{name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", default="outputs/train")
    ap.add_argument("--evals", nargs="*", default=["fair_main", "fair_parity", "fair_area"])
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    out = paths.REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    learning_curves(paths.REPO_ROOT / args.train, out)
    for name in args.evals:
        csv = paths.REPO_ROOT / "outputs" / "eval" / name / "episodes.csv"
        if csv.exists():
            eval_figure(csv, out, name)
        else:
            print(f"[figures] {csv} missing, skipped")


if __name__ == "__main__":
    main()

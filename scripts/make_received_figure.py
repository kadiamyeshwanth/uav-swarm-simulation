"""Learning curves of every full-training run of the leak-free mode (all six, none left out).

    python scripts/make_received_figure.py     # outputs/train/full_*_s*/progress.csv -> results/received/learning_curves_all_runs.{pdf,png}
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import COLOR, GRID, INK, LABEL, MUTED  # noqa: E402

from swarmsar import paths  # noqa: E402

STYLE = {1: "-", 2: "--", 3: ":"}


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)
    for ax, (enc, method) in zip(axes, (("gnn", "gnn_ppo"), ("mha", "mha_ppo")), strict=True):
        for seed in (1, 2, 3):
            d = pd.read_csv(paths.output_dir("train", f"full_{enc}_s{seed}") / "progress.csv")
            y = d["success_rate_mean50"].rolling(10, min_periods=1).mean()
            ax.plot(d["env_steps"] / 1e6, y, color=COLOR[method], ls=STYLE[seed], lw=1.8)
            ax.annotate(f"seed {seed}", (d["env_steps"].iloc[-1] / 1e6, y.iloc[-1]), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK)
        ax.set_title(f"{LABEL[method]}: every run", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Env steps (millions)")
        ax.set_xlim(0, 1.14)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="x", visible=False)
        ax.grid(axis="y", color=GRID)
        ax.tick_params(colors=MUTED)
    axes[0].set_ylabel("Rescue success (last 50 training episodes)")
    fig.tight_layout()
    out = paths.REPO_ROOT / "results" / "received"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"learning_curves_all_runs.{ext}")
    print(f"[figures] {out / 'learning_curves_all_runs.pdf'}")


if __name__ == "__main__":
    main()

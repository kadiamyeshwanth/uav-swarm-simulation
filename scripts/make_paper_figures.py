"""Figures for paper/main.tex that are not produced by scripts/make_figures.py.

    python scripts/make_paper_figures.py            # pipeline diagram + Unreal and dashboard images (light)
    python scripts/make_paper_figures.py --traj     # three-panel FastEnv episode figure (runs 3 short episodes;
                                                    # needs free RAM, so not while training or evaluation is running)
The trajectory figure uses one tuning seed (5000-5029 only) and the checkpoint named by --ckpt.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"


def pipeline() -> None:
    fig, ax = plt.subplots(figsize=(7.0, 2.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 33)
    ax.axis("off")
    steps = [("Patrol", "learned policy or\nscripted sweep", "#4c9be8"),
             ("Hear cue", "simulated voice cue:\nbearing, range", "#e0a646"),
             ("Call helpers", "up to 2 nearest\nfree drones", "#e0a646"),
             ("Close in", "approach the\nestimated position", "#e0a646"),
             ("Confirm", "true horizontal\ndistance $\\leq$ 10 m", "#5fb878")]
    w, gap = 16.0, 3.5
    for i, (t, s, c) in enumerate(steps):
        x = 1 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 12), w, 17, boxstyle="round,pad=0.4,rounding_size=1.5", fc="white", ec=c, lw=2))
        ax.text(x + w / 2, 25, t, ha="center", va="center", fontsize=9, fontweight="bold")
        ax.text(x + w / 2, 18, s, ha="center", va="center", fontsize=6.8)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.5, 20.5), xytext=(x + w + 0.5, 20.5),
                        arrowprops=dict(arrowstyle="->", lw=1.3))
    ax.add_patch(FancyBboxPatch((1, 1.5), 98, 7, boxstyle="round,pad=0.3,rounding_size=1.2", fc="#eef1f5", ec="#9aa5b1"))
    ax.text(50, 5, "scripted in the primary FastEnv comparisons: help calls, collision recovery, battery hand-over",
            ha="center", va="center", fontsize=7.2)
    fig.savefig(OUT / "fig_pipeline.pdf", bbox_inches="tight")
    plt.close(fig)


def images() -> None:
    from PIL import Image
    for src, dst, w in (("unreal/screenshots/swarmsar_mountain_front.png", "fig_unreal.jpg", 1400),
                        ("presentation/shots/dashboard_live_replay.png", "fig_dashboard.jpg", 1500)):
        im = Image.open(ROOT / src).convert("RGB")
        im = im.resize((w, int(im.height * w / im.width)))
        im.save(OUT / dst, quality=88)


def traj(ckpt: str, seed: int) -> None:
    import numpy as np
    import yaml

    sys.path.insert(0, str(ROOT))
    from swarmsar.env.fast_env import FastEnv
    from swarmsar.evaluation import env_config_for, make_method
    assert 5000 <= seed <= 5029, "tuning seeds only"
    env_cfg = yaml.safe_load((ROOT / "configs" / "pilot_received.yaml").read_text(encoding="utf-8"))["env"]
    tuned = yaml.safe_load((ROOT / "configs" / "baseline_params_received.yaml").read_text(
        encoding="utf-8"))["setups"]["main"]
    specs = [("GNN-PPO", make_method("ppo", checkpoint=ckpt)),
             ("Tuned lawnmower", make_method("lawnmower", params=tuned["lawnmower"][5])),
             ("Star sweep", make_method("star_sweep"))]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7))
    for ax, (name, m) in zip(axs, specs, strict=True):
        env = FastEnv(env_config_for(m, env_cfg, {"n_drones": 5}))
        obs = env.reset(seed=seed)
        m.reset(env)
        tr, done = [], False
        while not done:
            obs, _, d, _ = env.step(m.act(env, obs))
            tr.append(env.pos[:, :2].copy())
            done = d["__all__"]
        tr = np.array(tr)
        ax.imshow(env.coverage_map.T, origin="lower", extent=[-150, 150, -150, 150], cmap="Blues", alpha=0.35)
        for i in range(tr.shape[1]):
            ax.plot(tr[:, i, 0], tr[:, i, 1], lw=0.8)
        for vx, vy in env.victims:
            ax.plot(vx, vy, "o", mfc="none", mec="crimson", ms=5)
        ax.set_aspect("equal")
        ax.set_xlim(-150, 150)
        ax.set_ylim(-150, 150)
        ax.set_xticks([-100, 0, 100])
        ax.set_yticks([-100, 0, 100])
        ax.tick_params(labelsize=6)
        ax.set_title(f"{name}: {env.sim_time:.1f} s, {len(env.rescued_indices)}/{len(env.victims)}", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_traj.pdf", bbox_inches="tight")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", action="store_true")
    ap.add_argument("--ckpt", default=str(ROOT / "outputs" / "train" / "pilot_gnn_a_s0" / "final.pt"))
    ap.add_argument("--seed", type=int, default=5003)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline()
    images()
    if a.traj:
        traj(a.ckpt, a.seed)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()

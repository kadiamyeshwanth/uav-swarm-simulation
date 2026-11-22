"""Unattended pilot of configs/RETRAIN_PROTOCOL.md: one process at a time, resumable, no manual choice.

    python scripts/run_pilot.py      # log and done/failed line: outputs/train/pilot.log

Order: retune baselines (received mode) -> MHA-A, MHA-B, MHA-C -> reward selection (lowest mean
horizon-penalised time of the final MHA checkpoints on seeds 5000-5029, ties: earlier letter) -> GNN with
that reward -> evaluation of everything on 5000-5029. Re-running skips finished steps and continues
interrupted ones. It never trains anything else and never touches another seed block.
"""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from swarmsar import jobcache, paths  # noqa: E402

ROOT = paths.REPO_ROOT
LOG = paths.output_dir("train") / "pilot.log"
OUT = paths.output_dir("eval", "pilot")
SEEDS = list(range(5000, 5030))
CANDS = ("a", "b", "c")
KEY = "horizon_time_s"
PARAMS = ROOT / "configs" / "baseline_params_received.yaml"


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd: list, name: str, tries: int = 3, fatal_code: int = -1) -> int:
    """Run one step, retrying crashes (the steps resume themselves)."""
    for k in range(1, tries + 1):
        log(f"START {name} (try {k})")
        t = time.time()
        with open(LOG.with_name(f"pilot_{name}.out.log"), "a", encoding="utf-8") as f:
            code = subprocess.call([sys.executable, *cmd], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                                   env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
        log(f"END {name} exit {code} after {(time.time() - t) / 60:.1f} min")
        if code == 0 or code == fatal_code:
            return code
        time.sleep(20)
    return code


def train(enc: str, cand: str) -> bool:
    """True if a finished checkpoint exists."""
    run_dir = paths.output_dir("train", f"pilot_{enc}_{cand}_s0")
    if (run_dir / "final.pt").exists():
        return True
    cmd = ["scripts/train.py", "--config", f"configs/pilot_{enc}_{cand}.yaml", "--seed", "0"]
    if (run_dir / "resume.pt").exists():
        cmd.append("--resume")
    code = run(cmd, f"{enc}_{cand}", fatal_code=2)
    if code == 2:
        log(f"FAILED RUN {enc}_{cand}: non-finite loss (reported, not replaced)")
    return (run_dir / "final.pt").exists()


def episodes(label: str, method_name: str, n: int, ckpt=None, params=None, seeds=SEEDS) -> pd.DataFrame:
    from swarmsar.env.fast_env import FastEnv
    from swarmsar.evaluation import env_config_for, make_method, run_episode

    env_cfg = yaml.safe_load((ROOT / "configs" / "pilot_received.yaml").read_text(encoding="utf-8"))["env"]
    spec = (label, method_name, n, params, seeds, env_cfg, jobcache.code_sha(), jobcache.file_sha(ckpt) if ckpt else "")
    path = jobcache.job_path(OUT / "parts", spec)

    def go():
        m = make_method(method_name, checkpoint=str(ckpt) if ckpt else None, params=params)
        env = FastEnv(env_config_for(m, env_cfg, {"n_drones": n}))
        return [{"method": label, **run_episode(env, m, s)} for s in seeds]

    jobcache.run_cached(path, go)
    return jobcache.load([path])


def select(means: dict) -> str:
    """Lowest mean horizon-penalised time; ties go to the earlier letter (CANDS order)."""
    return min((c for c in CANDS if c in means), key=lambda c: means[c])


def main() -> None:
    log("PILOT START")
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)      # no idle sleep while this process lives
    if not PARAMS.exists():
        if run(["scripts/tune_baselines.py", "--received"], "retune") != 0 or not PARAMS.exists():
            raise RuntimeError("retune did not finish")
    finished = [c for c in CANDS if train("mha", c)]
    if not finished:
        raise RuntimeError("no MHA run finished")
    means = {}
    for c in finished:
        ck = paths.output_dir("train", f"pilot_mha_{c}_s0") / "final.pt"
        means[c] = float(episodes(f"mha_{c}", "ppo", 5, ckpt=ck)[KEY].mean())
    best = select(means)
    (OUT / "selection.json").write_text(json.dumps({"mean_horizon_time_s_by_candidate": means, "selected": best,
                                                    "rule": "min mean on seeds 5000-5029, MHA, 5 drones"}, indent=1))
    log(f"SELECTED reward {best.upper()} from {means}")
    gnn_ok = train("gnn", best)

    tuned = yaml.safe_load(PARAMS.read_text(encoding="utf-8"))["setups"]["main"]
    log("START final evaluation (seeds 5000-5029)")
    frames = []
    for n in (5, 3, 10):
        frames += [episodes(b, b, n, params=tuned[b][n]) for b in ("lawnmower", "greedy")]
        frames += [episodes(b, b, n) for b in ("random", "star_sweep")]
        for c in finished:
            frames.append(episodes(f"mha_{c}", "ppo", n, ckpt=paths.output_dir("train", f"pilot_mha_{c}_s0") / "final.pt"))
        if gnn_ok:
            frames.append(episodes(f"gnn_{best}", "ppo", n, ckpt=paths.output_dir("train", f"pilot_gnn_{best}_s0") / "final.pt"))
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(OUT / "episodes.csv", index=False)
    g = df.groupby(["n_drones", "method"])
    s = g[[KEY, "rescue_success_rate", "collisions", "energy_wh", "coverage_pct"]].mean()
    s["median_" + KEY] = g[KEY].median()
    s["unfinished_frac"] = g["all_rescued_censored"].mean()
    s.round(3).to_csv(OUT / "summary.csv")
    five = s.loc[5]
    lawn = five.loc["lawnmower", KEY]
    verdict = {}
    for m in [f"mha_{best}"] + ([f"gnn_{best}"] if gnn_ok else []):
        ok = bool(five.loc[m, KEY] <= 1.10 * lawn and five.loc[m, "unfinished_frac"] <= 0.05)
        verdict[m] = {"mean_horizon_time_s": float(five.loc[m, KEY]), "lawnmower": float(lawn),
                      "unfinished_frac": float(five.loc[m, "unfinished_frac"]), "meets_rule": ok}
    rec = "suggest full training" if any(v["meets_rule"] for v in verdict.values()) else "do not train further"
    (OUT / "verdict.json").write_text(json.dumps({"rule": "<= 1.10 x lawnmower and unfinished <= 0.05 at 5 drones",
                                                  "by_method": verdict, "recommendation": rec}, indent=1))
    log("SUMMARY 5 drones: " + "; ".join(f"{m} {five.loc[m, KEY]:.1f}s" for m in five.index))
    log(f"RECOMMENDATION (pre-written rule): {rec}")
    log("DONE")


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:      # noqa: BLE001 - the log must always end with DONE or FAILED
        log(f"FAILED: {type(exc).__name__}: {exc}")
        raise

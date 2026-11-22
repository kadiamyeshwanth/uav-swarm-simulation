"""Tune lawnmower and greedy per setup and swarm size, on seeds never used for evaluation.

    python scripts/tune_baselines.py   # -> configs/baseline_params.yaml + outputs/eval/tuning/episodes.csv

Protocol (fixed before the final evaluation was run): tuning seeds 5000-5029; criterion = mean
time-to-all-rescued; lawnmower lane spacing x speed, greedy speed; final evaluation on seeds
9000-9029. Speeds go up to the policies' own 15 m/s cap. Every configuration tried is kept in
the CSV. star_sweep (DisasterEnv's scripted patrol, 12 m/s) and random have nothing to tune.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from swarmsar import jobcache, paths  # noqa: E402
from swarmsar.evaluation import time_key  # noqa: E402

SEEDS = list(range(5000, 5030))
GRID = {
    "lawnmower": [{"spacing": float(s), "speed": v}
                  for s in (10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 140, 160, 200, 240, 280) for v in (12.0, 15.0)],
    "greedy": [{"speed": v} for v in (3.0, 6.0, 9.0, 12.0, 15.0)],
}
# --received: configs/RETRAIN_PROTOCOL.md information model, main setup, results kept apart
RECV = "--received" in sys.argv
SETUPS = {"main": "pilot_received.yaml", "parity": "pilot_received_parity.yaml",
          "area": "pilot_received_area.yaml"} if RECV else {"main": "eval_fair_main.yaml", "parity": "eval_fair_parity.yaml", "area": "eval_fair_area.yaml"}
KEY = "time_to_all_rescued_s"
WORKERS = 1 if RECV else 2
CAP = 15.0   # m/s, the policies' own speed limit


def job(a):
    from swarmsar.env.fast_env import FastEnv
    from swarmsar.evaluation import env_config_for, make_method, run_episode

    path, setup, env_cfg, name, params, n = a

    def run():
        m = make_method(name, params=params)
        # The baselines never read the observation extras; skipping them changes no episode
        # (tests/test_results_stats.py) and is faster.
        env = FastEnv(env_config_for(m, env_cfg, {"n_drones": n, "obs_extras": False}))
        return [{"setup": setup, "method": name, **params, **run_episode(env, m, s)} for s in SEEDS]

    return jobcache.run_cached(path, run)


def main() -> None:
    out = paths.output_dir("eval", "tuning_received" if RECV else "tuning")
    code = jobcache.code_sha()
    jobs = []
    for setup, f in SETUPS.items():
        cfg = yaml.safe_load((paths.REPO_ROOT / "configs" / f).read_text(encoding="utf-8"))
        for n in cfg["n_drones"]:
            for name, g in GRID.items():
                for p in g:
                    spec = (setup, cfg["env"], name, p, n, SEEDS, code)
                    jobs.append((jobcache.job_path(out / "parts", spec), setup, cfg["env"], name, p, n))
    have = sum(j[0].exists() for j in jobs)
    print(f"[tune] {len(jobs)} jobs, {have} already finished", flush=True)
    with ProcessPoolExecutor(WORKERS) as ex:
        for k, _ in enumerate(ex.map(job, jobs), 1):
            if k % 10 == 0:
                print(f"[tune] {k}/{len(jobs)}", flush=True)
    df = jobcache.load([j[0] for j in jobs])     # raises unless every job is finished
    df.to_csv(out / "episodes.csv", index=False)
    res: dict = {}
    for (setup, name, n), g in df.groupby(["setup", "method", "n_drones"]):
        keys = list(GRID[name][0])
        best = g.groupby(keys)[time_key(g)].mean().idxmin()
        best = best if isinstance(best, tuple) else (best,)
        res.setdefault(setup, {}).setdefault(name, {})[int(n)] = {
            k: float(v) for k, v in zip(keys, best, strict=True)}
        for k, v in zip(keys, best, strict=True):
            vals = sorted({p[k] for p in GRID[name]})
            if v in (vals[0], vals[-1]) and not (k == "speed" and v == CAP):
                print(f"[tune] WARNING {setup} n={n} {name}: best {k}={v} is at the edge of the grid")
    (paths.REPO_ROOT / "configs" / ("baseline_params_received.yaml" if RECV else "baseline_params.yaml")).write_text(
        "# Written by scripts/tune_baselines.py (tuning seeds 5000-5029, never used for evaluation).\n"
        + yaml.safe_dump({"setups": res}, sort_keys=False), encoding="utf-8")
    print(yaml.safe_dump(res, sort_keys=False))


if __name__ == "__main__":
    main()

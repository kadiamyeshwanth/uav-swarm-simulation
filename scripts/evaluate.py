"""Evaluate methods in FastEnv and write per-episode metrics (PROJECT_PLAN §6).

    python scripts/evaluate.py --config configs/eval_main.yaml
    python scripts/evaluate.py --config configs/eval_main.yaml --methods lawnmower greedy --episodes 5

Every method sees the same episode seeds (seed_base … seed_base+episodes−1), so
victim placements and initial batteries are paired across methods. Learned
methods are evaluated from frozen checkpoints (final.pt of every training seed
matching the glob; the newest ckpt_*.pt if a run has not finished yet — the
checkpoint used is recorded in every row), acting deterministically.

Output: <out>/episodes.csv (one row per method × train seed × swarm size ×
episode) and <out>/eval_config.yaml.
"""

from __future__ import annotations

import argparse
import glob
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from swarmsar import paths  # noqa: E402
from swarmsar.evaluation import time_key  # noqa: E402


def resolve_checkpoints(pattern: str) -> list:
    """final.pt per run dir if present, else the newest ckpt_*.pt."""
    pattern = str(paths.REPO_ROOT / pattern) if not Path(pattern).is_absolute() else pattern
    run_dirs = sorted({Path(p).parent for p in glob.glob(pattern.replace("final.pt", "*.pt"))})
    out = []
    for d in run_dirs:
        if "_smoke" in d.name:
            continue
        final = d / "final.pt"
        ck = final if final.exists() else max(d.glob("ckpt_*.pt"), default=None)
        if ck is not None:
            out.append(ck)
    return out


def _job(args):
    import torch

    torch.set_num_threads(1)
    from swarmsar.env.fast_env import FastEnv
    from swarmsar.evaluation import env_config_for, make_method, run_episode

    name, base, ckpt, train_seed, env_cfg, env_over, n, seeds, scenario, params = args[:10]
    if len(args) > 10:      # resumable configs: one file per finished job
        from swarmsar import jobcache

        jobcache.run_cached(args[10], lambda: _job(args[:10]))
        return pd.read_csv(args[10], float_precision="round_trip").to_dict("records")
    method = make_method(base, checkpoint=ckpt, seed=0, params=params)
    over = {**(env_over or {}), "n_drones": n}
    if scenario is not None:
        over["scenario"] = scenario
    env = FastEnv(env_config_for(method, env_cfg, over))
    rows = []
    for s in seeds:
        m = run_episode(env, method, s)
        row = {"method": name, "train_seed": train_seed, "checkpoint": ckpt or "", **m}
        if scenario is not None:
            row["scenario"] = scenario
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--methods", nargs="*", default=None, help="subset of method names")
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--n-drones", type=int, nargs="*", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--scenarios", nargs="*", default=None, help="subset of the config's scenarios")
    ap.add_argument("--skip-uncalibrated", action="store_true",
                    help="skip scenarios without measured sensor models instead of failing")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    episodes = args.episodes or cfg.get("episodes", 30)
    seeds = list(range(cfg.get("seed_base", 1000), cfg.get("seed_base", 1000) + episodes))
    sizes = args.n_drones or cfg.get("n_drones", [5])
    out = Path(args.out or paths.REPO_ROOT / cfg.get("out", "outputs/eval/main"))
    out.mkdir(parents=True, exist_ok=True)

    # Optional scenario sweep (configs/eval_scenarios.yaml). Without a "scenarios" key the
    # behaviour and the output columns are exactly as before.
    scenarios = [None]
    skipped = []
    if cfg.get("scenarios"):
        from swarmsar.env.fast_env import FastEnv
        from swarmsar.env.scenarios import ScenarioNotCalibrated

        scenarios = []
        for scn in args.scenarios or cfg["scenarios"]:
            try:
                FastEnv({**cfg["env"], "scenario": scn})      # loads + validates the measured model
                scenarios.append(scn)
            except ScenarioNotCalibrated as exc:
                if not args.skip_uncalibrated:
                    raise SystemExit(f"[eval] {exc} (use --skip-uncalibrated to evaluate the other scenarios)") from None
                print(f"[eval] SKIPPED scenario {scn!r}: not calibrated", flush=True)
                skipped.append(scn)
        if not scenarios:
            raise SystemExit("[eval] no calibrated scenario to evaluate")

    # Tuned baseline parameters (scripts/tune_baselines.py), keyed method -> swarm size.
    tuned = {}
    if cfg.get("baseline_params"):
        pfile = paths.REPO_ROOT / cfg["baseline_params"]
        if not pfile.exists():
            raise SystemExit(f"[eval] {pfile} missing: run scripts/tune_baselines.py first")
        tuned = yaml.safe_load(pfile.read_text(encoding="utf-8"))["setups"][cfg["baseline_setup"]]

    jobs = []
    used = []
    for m in cfg["methods"]:
        name = m["name"]
        if args.methods and name not in args.methods:
            continue
        base = m.get("type", name)
        if "checkpoints" in m:
            cks = resolve_checkpoints(m["checkpoints"])
            if not cks:
                print(f"[eval] {name}: no checkpoints match {m['checkpoints']}, skipped")
                continue
            entries = []
            for ck in cks:
                tseed = yaml.safe_load((ck.parent / "config.yaml").read_text(encoding="utf-8")).get("seed")
                entries.append((str(ck), tseed))
        else:
            entries = [(None, "")]
        for ck, tseed in entries:
            used.append({"method": name, "checkpoint": ck, "train_seed": tseed})
            for scn in scenarios:
                for n in sizes:
                    jobs.append((name, "ppo" if ck else base, ck, tseed, cfg["env"], m.get("env"), n, seeds, scn,
                                 tuned.get(base, {}).get(n)))

    parts = []
    if cfg.get("baseline_params"):     # resumable: finished jobs survive a power loss
        from swarmsar import jobcache

        code = jobcache.code_sha()
        parts = [jobcache.job_path(out / "parts", (*j, code, jobcache.file_sha(j[2]) if j[2] else "")) for j in jobs]
        jobs = [(*j, p) for j, p in zip(jobs, parts, strict=True)]
        print(f"[eval] {sum(p.exists() for p in parts)} of {len(parts)} jobs already finished", flush=True)
    print(f"[eval] {len(jobs)} jobs × {episodes} episodes → {out}", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(_job, jobs):
            rows += r
            tag = f" {r[0]['scenario']:>6}" if "scenario" in r[0] else ""
            print(f"[eval] {r[0]['method']:>16}{tag} n={r[0]['n_drones']:>2} seed={r[0]['train_seed']!s:>2}: "
                  f"success {pd.DataFrame(r)['rescue_success_rate'].mean():.3f}, "
                  f"t_all {pd.DataFrame(r)[time_key(r[0])].mean():.1f}s", flush=True)
    if parts:
        df = jobcache.load(parts)
    else:
        df = pd.DataFrame(rows)
    path = out / "episodes.csv"
    if args.methods and path.exists():   # partial re-run: replace only those methods
        old = pd.read_csv(path)
        df = pd.concat([old[~old["method"].isin(args.methods)], df], ignore_index=True)
    df.to_csv(path, index=False)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=paths.REPO_ROOT, text=True).strip()
    except Exception:
        commit = "unknown"
    (out / "eval_config.yaml").write_text(yaml.safe_dump(
        {**cfg, "episodes": episodes, "seeds": seeds, "n_drones": sizes, "checkpoints_used": used,
         **({"scenarios_evaluated": scenarios, "scenarios_skipped": skipped} if cfg.get("scenarios") else {}),
         "git_commit": commit, "command": " ".join(sys.argv)}, sort_keys=False), encoding="utf-8")
    print(f"[eval] wrote {len(df)} rows → {path}")


if __name__ == "__main__":
    main()

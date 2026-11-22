"""Train a shared-parameter PPO swarm policy in FastEnv.

    python scripts/train.py --config configs/gnn_ppo.yaml --seed 0
    python scripts/train.py --config configs/gnn_ppo.yaml --seed 0 --smoke   # 5-minute check

Writes to outputs/train/<run>/ (run = <config name>_s<seed> unless --run):
    config.yaml      resolved config + seed + git commit
    progress.csv     one row per PPO update (reward, success, losses, KL, steps/s)
    episodes.csv     one row per finished training episode (all §6 metrics)
    ckpt_*.pt        checkpoints every `ckpt_every` updates, plus final.pt
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from swarmsar import paths  # noqa: E402
from swarmsar.agents.ppo import PPOTrainer, SwarmPolicy, save_checkpoint, to_torch  # noqa: E402
from swarmsar.env.fast_env import FastEnv  # noqa: E402


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=paths.REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


class CsvLog:
    def __init__(self, path: Path):
        self.path, self.f, self.w, self.append = path, None, None, False

    def write(self, row: dict) -> None:
        if self.w is None:
            old = self.append and self.path.exists()
            self.f = open(self.path, "a" if old else "w", newline="", encoding="utf-8")
            self.w = csv.DictWriter(self.f, fieldnames=list(row))
            if not old:
                self.w.writeheader()
        self.w.writerow(row)
        self.f.flush()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run", default=None)
    ap.add_argument("--smoke", action="store_true", help="stop after 5 minutes of wall time")
    ap.add_argument("--resume", action="store_true",
                    help="continue from resume.pt (optimiser and counters; the random stream restarts)")
    ap.add_argument("--max-hours", type=float, default=None, help="override train.max_hours")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tcfg, pcfg, ecfg = cfg["train"], cfg.get("policy", {}), cfg["env"]
    run = args.run or f"{Path(args.config).stem}_s{args.seed}" + ("_smoke" if args.smoke else "")
    out = paths.output_dir("train", run)
    max_hours = args.max_hours if args.max_hours is not None else tcfg.get("max_hours", 1e9)
    if args.smoke:
        max_hours = 5.0 / 60.0
    (out / "config.yaml").write_text(yaml.safe_dump(
        {**cfg, "seed": args.seed, "git_commit": git_commit(), "max_hours": max_hours,
         "command": " ".join(sys.argv)}, sort_keys=False), encoding="utf-8")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(int(tcfg.get("torch_threads", 1)))

    ecfg = {**ecfg, "action_mode": "direct"}
    n_envs = int(tcfg.get("n_envs", 8))
    envs = [FastEnv(ecfg, seed=args.seed * 10_000 + k) for k in range(n_envs)]
    policy_kwargs = {"encoder": pcfg.get("encoder", "gnn"), "hidden": pcfg.get("hidden", 64),
                     "gat_layers": pcfg.get("gat_layers", 3), "heads": pcfg.get("heads", 4)}
    if envs[0].recv:
        from swarmsar.env.received import TOKEN_DIM

        policy_kwargs["tok_dim"] = TOKEN_DIM
    policy = SwarmPolicy(**policy_kwargs)
    trainer = PPOTrainer(policy, lr=tcfg.get("lr", 3e-4), gamma=tcfg.get("gamma", 0.99),
                         lam=tcfg.get("lam", 0.95), clip=tcfg.get("clip", 0.2),
                         ent_coef=tcfg.get("ent_coef", 0.01), vf_coef=tcfg.get("vf_coef", 0.5),
                         epochs=tcfg.get("epochs", 4), minibatches=tcfg.get("minibatches", 4))
    reward_scale = float(tcfg.get("reward_scale", 0.1))
    T = int(tcfg.get("rollout", 256))
    total = int(tcfg.get("total_env_steps", 10_000_000))
    ckpt_every = int(tcfg.get("ckpt_every", 50))
    lr0 = trainer.opt.param_groups[0]["lr"]

    prog = CsvLog(out / "progress.csv")
    epis = CsvLog(out / "episodes.csv")
    obs = [e.reset() for e in envs]
    ep_ret = np.zeros(n_envs)
    ep_count, env_steps, update = 0, 0, 0
    resume_file, wall0 = out / "resume.pt", 0.0
    if args.resume and resume_file.exists():
        ck = torch.load(resume_file, weights_only=False)
        policy.load_state_dict(ck["state_dict"])
        trainer.opt.load_state_dict(ck["opt"])
        ep_count, env_steps, update, wall0 = ck["ep_count"], ck["env_steps"], ck["update"], ck["wall"]
        torch.manual_seed(args.seed + 1_000_003 * update)
        np.random.seed(args.seed + 1_000_003 * update)
        for k, e in enumerate(envs):
            e.rng = np.random.default_rng([args.seed, update, k])
        obs = [e.reset() for e in envs]
        for log in (prog, epis):           # drop rows written after the saved state
            if log.path.exists():
                import pandas as pd

                d = pd.read_csv(log.path)
                d[d["update"] <= update].to_csv(log.path, index=False)
            log.append = True
        with open(out / "config.yaml", "a", encoding="utf-8") as f:
            f.write(f"resumed_at_update_{update}: random streams restarted\n")
        print(f"[train] resumed at update {update}, {env_steps:,} steps", flush=True)
    recent: list = []
    t0 = time.time()
    TIME_KEY = "horizon_time_s" if envs[0].recv else "time_to_all_rescued_s"
    print(f"[train] {run}: {n_envs} envs × {envs[0].n} drones, rollout {T}, target {total:,} env steps, "
          f"max {max_hours:.2f} h → {out}", flush=True)

    while env_steps < total and (time.time() - t0) < max_hours * 3600:
        t_upd = time.time()
        buf = {"in": [], "act": [], "logp": [], "val": [], "rew": [], "done": []}
        for _ in range(T):
            inp = [e.policy_inputs(o) for e, o in zip(envs, obs, strict=True)]
            b = to_torch(inp)
            a, lp, v = trainer.act(b)
            a_np = a.numpy()
            rew = np.zeros((n_envs, envs[0].n), dtype=np.float32)
            done = np.zeros(n_envs, dtype=np.float32)
            for k, e in enumerate(envs):
                o2, r, d, _ = e.step(a_np[k])
                rew[k] = [r[x] for x in e.drone_ids]
                ep_ret[k] += rew[k].mean()
                if d["__all__"]:
                    done[k] = 1.0
                    m = e.episode_metrics()
                    ep_count += 1
                    row = {"episode": ep_count, "env_steps": env_steps + k + 1, "update": update,
                           "return": ep_ret[k], **m}
                    epis.write(row)
                    recent.append(row)
                    ep_ret[k] = 0.0
                    o2 = e.reset()
                obs[k] = o2
            env_steps += n_envs
            buf["in"].append(b)
            buf["act"].append(a)
            buf["logp"].append(lp)
            buf["val"].append(v)
            buf["rew"].append(torch.as_tensor(rew * reward_scale))
            buf["done"].append(torch.as_tensor(done))
        t_roll = time.time() - t_upd

        with torch.no_grad():
            last_v = policy.value(to_torch([e.policy_inputs(o) for e, o in zip(envs, obs, strict=True)]))
        val = torch.stack(buf["val"])
        adv, ret = trainer.gae(torch.stack(buf["rew"]), val, torch.stack(buf["done"]), last_v)
        flat = {k: torch.cat([x[k] for x in buf["in"]]) for k in buf["in"][0]}
        frac = 1.0 - env_steps / total
        for g in trainer.opt.param_groups:
            g["lr"] = lr0 * max(frac, 0.05)
        stats = trainer.update(flat, torch.cat(buf["act"]), torch.cat(buf["logp"]),
                               adv.reshape(-1, adv.shape[-1]), ret.reshape(-1, ret.shape[-1]))
        update += 1

        win = recent[-50:]
        def avg(key, win=win):
            vals = [r[key] for r in win if r[key] == r[key]]
            return float(np.mean(vals)) if vals else float("nan")
        elapsed = time.time() - t0
        row = {"update": update, "env_steps": env_steps, "episodes": ep_count, "wall_s": round(elapsed, 1),
               "steps_per_s": round(n_envs * T / (time.time() - t_upd), 1),
               "rollout_s": round(t_roll, 2),
               "ep_return_mean50": avg("return"), "success_rate_mean50": avg("rescue_success_rate"),
               "time_to_all_mean50": avg(TIME_KEY), "coverage_mean50": avg("coverage_pct"),
               "collisions_mean50": avg("collisions"), "energy_wh_mean50": avg("energy_wh"),
               **stats, "log_std": float(policy.log_std.detach().mean()), "lr": trainer.opt.param_groups[0]["lr"]}
        prog.write(row)
        if update % 10 == 1:
            print(f"[train] upd {update} steps {env_steps:,} eps {ep_count} | ret {row['ep_return_mean50']:.1f} "
                  f"succ {row['success_rate_mean50']:.3f} t_all {row['time_to_all_mean50']:.1f}s "
                  f"cov {row['coverage_mean50']:.1f}% | pl {stats['policy_loss']:.3f} vl {stats['value_loss']:.3f} "
                  f"ent {stats['entropy']:.2f} kl {stats['approx_kl']:.4f} | {row['steps_per_s']:.0f} steps/s",
                  flush=True)
        if not all(np.isfinite(v) for v in stats.values()):
            print("[train] FAILED: non-finite loss", flush=True)
            raise SystemExit(2)
        if update % 10 == 0:
            tmp = out / "resume.tmp"
            torch.save({"state_dict": policy.state_dict(), "opt": trainer.opt.state_dict(), "ep_count": ep_count,
                        "env_steps": env_steps, "update": update, "wall": wall0 + time.time() - t0}, tmp)
            tmp.replace(resume_file)
        if update % ckpt_every == 0:
            save_checkpoint(out / f"ckpt_{update:05d}.pt", policy, policy_kwargs,
                            {"env_steps": env_steps, "update": update, "config": cfg, "seed": args.seed})

    save_checkpoint(out / "final.pt", policy, policy_kwargs,
                    {"env_steps": env_steps, "update": update, "config": cfg, "seed": args.seed})
    print(f"[train] done: {env_steps:,} env steps, {ep_count} episodes, {(time.time() - t0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()

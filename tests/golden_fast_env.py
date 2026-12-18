"""Fingerprint fixed-seed FastEnv episodes (used to prove `clear` stays bit-for-bit identical).

    python tests/golden_fast_env.py --write    # regenerate tests/data/fast_env_golden.json
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from swarmsar.env.fast_env import FastEnv  # noqa: E402

HARD = {"n_victims": 5, "acoustic_radius": 25.0, "victim_radius": [10.0, 135.0]}
CASES = {
    "hard5_direct": ({**HARD, "n_drones": 5}, "random", 1000),
    "hard3_direct": ({**HARD, "n_drones": 3}, "random", 1001),
    "hard10_direct": ({**HARD, "n_drones": 10}, "random", 1002),
    "hard5_nocomm": ({**HARD, "n_drones": 5, "comms": False}, "random", 1003),
    "parity5_residual": ({"n_drones": 5, "action_mode": "residual"}, "zero", 1004),
    "lowbatt5": ({**HARD, "n_drones": 5, "energy": {"initial_soc": [0.2, 0.3]}}, "random", 1005),
    "area5": ({**HARD, "n_drones": 5, "victim_sampling": "area"}, "random", 1006),
}


def fingerprint(cfg: dict, policy: str, seed: int, steps: int = 400) -> dict:
    env = FastEnv(cfg)
    obs = env.reset(seed=seed)
    rng = np.random.default_rng(seed + 7)
    h = hashlib.sha256()
    h.update(np.concatenate(list(obs.values())).tobytes())
    for _ in range(steps):
        a = rng.uniform(-1, 1, (env.n, 3)) if policy == "random" else np.zeros((env.n, 3))
        obs, r, d, _ = env.step(a)
        h.update(np.concatenate(list(obs.values())).tobytes())
        h.update(np.array(list(r.values())).tobytes())
        if d["__all__"]:
            break
    m = env.episode_metrics()
    return {"sha256": h.hexdigest(), "steps": env.current_step,
            "metrics": {k: (None if v != v else v) for k, v in m.items()}}


def compute() -> dict:
    return {name: fingerprint(*args) for name, args in CASES.items()}


if __name__ == "__main__":
    out = Path(__file__).parent / "data" / "fast_env_golden.json"
    res = compute()
    if "--write" in sys.argv:
        out.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"wrote {out}")
    else:
        print(json.dumps(res, indent=1)[:2000])

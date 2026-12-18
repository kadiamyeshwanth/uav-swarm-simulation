"""Episode runner and method factory shared by scripts/evaluate.py and the tests.

A *method* is any object with ``action_mode``, ``reset(env)`` and ``act(env, obs)``.
"""

from __future__ import annotations

import copy
from typing import Optional

import numpy as np
import torch

from swarmsar.agents.baselines import BASELINES, make_baseline
from swarmsar.env.fast_env import FastEnv


class PPOMethod:
    """A frozen PPO checkpoint, acting deterministically (mean action)."""

    action_mode = "direct"

    def __init__(self, checkpoint: str, deterministic: bool = True):
        from swarmsar.agents.ppo import load_policy

        self.policy = load_policy(checkpoint)
        self.deterministic = deterministic
        self.checkpoint = str(checkpoint)

    def reset(self, env) -> None:
        pass

    @torch.no_grad()
    def act(self, env, obs) -> np.ndarray:
        from swarmsar.agents.ppo import to_torch

        b = to_torch([env.policy_inputs(obs)])
        d = self.policy.dist(b)
        a = d.mean if self.deterministic else d.sample()
        return a[0].numpy()


def time_key(df) -> str:
    """Column holding the (horizon-penalised) time to all rescued: renamed in info_model 'received'."""
    return "horizon_time_s" if "horizon_time_s" in df else "time_to_all_rescued_s"


def make_method(name: str, checkpoint: Optional[str] = None, seed: int = 0, params: Optional[dict] = None):
    if name in BASELINES:
        return make_baseline(name, seed=seed, **(params or {}))
    if checkpoint is None:
        raise ValueError(f"method {name!r} needs a checkpoint")
    return PPOMethod(checkpoint)


def env_config_for(method, env_cfg: dict, overrides: Optional[dict] = None) -> dict:
    cfg = copy.deepcopy(env_cfg)
    cfg.update(overrides or {})
    cfg["action_mode"] = method.action_mode
    return cfg


def run_episode(env: FastEnv, method, seed: int) -> dict:
    obs = env.reset(seed=seed)
    method.reset(env)
    done = False
    while not done:
        obs, _, dones, _ = env.step(method.act(env, obs))
        done = dones["__all__"]
    m = env.episode_metrics()
    m["seed"] = seed
    return m

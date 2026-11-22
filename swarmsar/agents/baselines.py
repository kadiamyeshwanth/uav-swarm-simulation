"""
baselines.py — scripted comparators for the SwarmSAR swarm (WP-5)
=================================================================

Every baseline is a controller ``act(env) -> actions [N, 3]`` for a FastEnv in
``action_mode: direct`` (action = desired patrol velocity / MAX_SPEED), except
``star_sweep`` which is the DisasterEnv default (``action_mode: residual`` with a
zero correction). The rescue interrupt, reroute and delegation logic is the
env's own and identical for every method; baselines only decide where to patrol.

Baselines use only what a drone has on board: its own position and its own
coverage knowledge (``env.known[i]``: own footprint + maps received over comms).

* ``random``     — i.i.d. uniform actions every step ("no PPO" ablation).
* ``lawnmower``  — boustrophedon sweep; the patrol disk is split into N
  equal-area vertical strips, one per drone, lanes 10 m apart (= footprint).
* ``greedy``     — fly to the nearest cell inside the patrol disk that this
  drone does not yet know as seen; re-target when it becomes seen.
* ``star_sweep`` — DisasterEnv's scripted star sweep.
"""

from __future__ import annotations

import math
from typing import List

import numpy as np

LANE_SPACING = 10.0   # m, = 5-cell (10 m) camera footprint


class RandomPolicy:
    action_mode = "direct"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def reset(self, env) -> None:
        pass

    def act(self, env, obs=None) -> np.ndarray:
        return self.rng.uniform(-1.0, 1.0, size=(env.n, 3))


class StarSweepPolicy:
    action_mode = "residual"

    def reset(self, env) -> None:
        pass

    def act(self, env, obs=None) -> np.ndarray:
        return np.zeros((env.n, 3))


def _velocity_to(env, i: int, target, speed: float) -> np.ndarray:
    d = np.asarray(target, dtype=float) - env.pos[i, :2]
    dist = float(np.hypot(*d))
    v = d / dist * min(speed, dist / env.cfg.dt) if dist > 1e-6 else np.zeros(2)
    return np.array([v[0], v[1], 0.0]) / env.MAX_SPEED


def _strip_edges(n: int, R: float) -> np.ndarray:
    """x-edges splitting a disk of radius R into n equal-area vertical strips."""
    def area_left(x):   # area of the disk with abscissa < x
        x = np.clip(x, -R, R)
        return R * R * (np.arcsin(x / R) + math.pi / 2) + x * np.sqrt(R * R - x * x)

    total = math.pi * R * R
    edges = [-R]
    for k in range(1, n):
        lo, hi = -R, R
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if area_left(mid) < total * k / n else (lo, mid)
        edges.append(0.5 * (lo + hi))
    edges.append(R)
    return np.array(edges)


def lawnmower_waypoints(n: int, R: float, spacing: float = LANE_SPACING) -> List[np.ndarray]:
    edges = _strip_edges(n, R)
    out = []
    for k in range(n):
        x0, x1 = edges[k], edges[k + 1]
        nl = max(1, int(math.ceil((x1 - x0) / spacing)))
        xs = x0 + (np.arange(nl) + 0.5) * (x1 - x0) / nl
        wps, up = [], True
        for x in xs:
            h = math.sqrt(max(R * R - x * x, 0.0)) - spacing / 2
            h = max(h, 0.0)
            ys = (-h, h) if up else (h, -h)
            wps += [(x, ys[0]), (x, ys[1])]
            up = not up
        out.append(np.array(wps))
    return out


class LawnmowerPolicy:
    action_mode = "direct"

    def __init__(self, speed: float = 12.0, arrive: float = 3.0, spacing: float = LANE_SPACING):
        self.speed, self.arrive, self.spacing = speed, arrive, spacing

    def reset(self, env) -> None:
        wps = lawnmower_waypoints(env.n, env.PATROL_RADIUS, self.spacing)
        # Assign strips to drones by start position (minimises crossing at take-off)
        starts = np.array([w[0] for w in wps])
        order_strips = np.argsort(starts[:, 0])
        order_drones = np.argsort(env.pos[:, 0])
        self.wps = [None] * env.n
        for s, d in zip(order_strips, order_drones, strict=True):
            self.wps[d] = wps[s]
        self.idx = np.zeros(env.n, dtype=int)

    def act(self, env, obs=None) -> np.ndarray:
        a = np.zeros((env.n, 3))
        for i in range(env.n):
            w = self.wps[i]
            while self.idx[i] < len(w) and np.hypot(*(w[self.idx[i]] - env.pos[i, :2])) < self.arrive:
                self.idx[i] += 1
            if self.idx[i] >= len(w):          # sweep done: start over
                self.idx[i] = 0
            a[i] = _velocity_to(env, i, w[self.idx[i]], self.speed)
        return a


class GreedyNearestUnseenPolicy:
    action_mode = "direct"

    def __init__(self, speed: float = 12.0):
        self.speed = speed

    def reset(self, env) -> None:
        self.target = [None] * env.n
        self.cells = env.cell_xy[env.cell_in_disk]                    # [M, 2]
        self.cell_idx = np.argwhere(env.cell_in_disk)                 # [M, 2]

    def _pick(self, env, i: int):
        known = env.known[i][self.cell_idx[:, 0], self.cell_idx[:, 1]]
        if known.all():
            return None
        cand = np.flatnonzero(~known)
        d = np.hypot(*(self.cells[cand] - env.pos[i, :2]).T)
        return int(cand[np.argmin(d)])

    def act(self, env, obs=None) -> np.ndarray:
        a = np.zeros((env.n, 3))
        for i in range(env.n):
            t = self.target[i]
            if t is None or env.known[i][tuple(self.cell_idx[t])]:
                t = self.target[i] = self._pick(env, i)
            if t is not None:
                a[i] = _velocity_to(env, i, self.cells[t], self.speed)
        return a


BASELINES = {
    "random": RandomPolicy,
    "lawnmower": LawnmowerPolicy,
    "greedy": GreedyNearestUnseenPolicy,
    "star_sweep": StarSweepPolicy,
}


def make_baseline(name: str, seed: int = 0, **params):
    cls = BASELINES[name]
    return cls(seed=seed, **params) if cls is RandomPolicy else cls(**params)

"""Least-squares bearing intersection (2-D triangulation) in the world NED frame.

Each drone *i* at world position ``p_i = (x_i, y_i)`` reports a horizontal
bearing ``θ_i`` towards the victim, measured from +X (north) towards +Y (east),
i.e. ``θ = atan2(Δy, Δx)`` — the same convention ``DisasterEnv`` uses for DoA
(``x + r cos θ``, ``y + r sin θ``). The victim lies on the ray
``p_i + r_i (cos θ_i, sin θ_i)``, ``r_i > 0``.

With the ray's unit normal ``n_i = (-sin θ_i, cos θ_i)`` each ray gives one
linear equation ``n_i · x = n_i · p_i``. Stacking two or more and solving in
the (optionally weighted) least-squares sense minimises the sum of squared
perpendicular distances from the estimate to the bearing lines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np


@dataclass
class LocaliserResult:
    x: float
    y: float
    residual_rms: float          # RMS perpendicular distance to the bearing lines (m)
    ranges: List[float]          # signed distance along each ray; negative = behind that drone
    n_bearings: int
    condition: float             # condition number of the normal-equation matrix
    distances: List[float] = field(default_factory=list)   # per-line perpendicular distance (m)

    @property
    def xy(self) -> tuple[float, float]:
        return (self.x, self.y)

    @property
    def all_in_front(self) -> bool:
        return all(r > 0 for r in self.ranges)


def localise_from_bearings(
    positions: Sequence[Sequence[float]],
    bearings_rad: Sequence[float],
    weights: Optional[Sequence[float]] = None,
    min_angle_deg: float = 2.0,
) -> LocaliserResult:
    """Victim (x, y) from two or more drone positions and bearings.

    Parameters
    ----------
    positions     : ``[(x, y[, z]), ...]`` world NED positions (z ignored).
    bearings_rad  : bearing of the victim from each drone (rad, from +X towards +Y).
    weights       : optional per-bearing weights (e.g. 1/σ²); default all 1.
    min_angle_deg : reject geometry whose bearing lines are all within this angle
                    of parallel (the intersection is then undefined / unstable).

    Raises ``ValueError`` for fewer than two bearings, mismatched lengths, or
    (near-)parallel bearing lines.
    """
    P = np.asarray([[float(p[0]), float(p[1])] for p in positions], dtype=float)
    th = np.asarray(bearings_rad, dtype=float).reshape(-1)
    if len(P) != len(th):
        raise ValueError(f"{len(P)} positions but {len(th)} bearings")
    if len(th) < 2:
        raise ValueError("need at least two bearings to intersect")
    w = np.ones(len(th)) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    if len(w) != len(th) or np.any(w < 0) or not np.any(w > 0):
        raise ValueError("weights must be non-negative, one per bearing, not all zero")

    # Largest angle between any two lines (mod 180°): if tiny, geometry is degenerate.
    mod = np.mod(th, math.pi)
    diff = np.abs(mod[:, None] - mod[None, :])
    spread = np.max(np.minimum(diff, math.pi - diff))
    if spread < math.radians(min_angle_deg):
        raise ValueError(f"bearing lines are nearly parallel (max spread "
                         f"{math.degrees(spread):.2f} deg < {min_angle_deg} deg)")

    N = np.stack([-np.sin(th), np.cos(th)], axis=1)          # unit normals
    b = np.sum(N * P, axis=1)
    A = N.T @ (w[:, None] * N)
    rhs = N.T @ (w * b)
    est = np.linalg.solve(A, rhs)

    dist = N @ est - b                                       # signed perpendicular distances
    D = np.stack([np.cos(th), np.sin(th)], axis=1)
    ranges = np.sum(D * (est[None, :] - P), axis=1)
    rms = float(math.sqrt(np.sum(w * dist ** 2) / np.sum(w)))
    return LocaliserResult(
        x=float(est[0]), y=float(est[1]), residual_rms=rms,
        ranges=[float(r) for r in ranges], n_bearings=len(th),
        condition=float(np.linalg.cond(A)), distances=[float(abs(d)) for d in dist],
    )


def pixel_to_bearing(u: float, image_width: int, hfov_deg: float, camera_yaw_rad: float) -> float:
    """World bearing (rad) of image column ``u`` for a level, forward-looking pinhole camera.

    ``camera_yaw_rad`` is the camera's world yaw (vehicle yaw + gimbal yaw) in the
    same NED convention; columns right of centre bear clockwise (towards +Y).
    """
    fx = (image_width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    offset = math.atan2(u - image_width / 2.0, fx)
    return (camera_yaw_rad + offset + math.pi) % (2 * math.pi) - math.pi

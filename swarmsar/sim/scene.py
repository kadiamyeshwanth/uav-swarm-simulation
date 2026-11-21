"""Scene control for the SwarmSAR_Mountain map: victims, fog, time of day.

The map (built by ``unreal/scripts/build_swarmsar_map.py`` and ``add_victims.py``)
contains UE mannequins named ``Victim_NN_standing`` / ``Victim_NN_lying`` and ships a
meta file with a ground-height grid in AirSim world NED (origin = PlayerStart). This
module moves those mannequins to the episode's victim positions on the ground, tags
them for segmentation, and sets fog / sun position.

Every method fails soft (returns False / empty) when the running map has no victim
actors, so the env still works on maps without them (e.g. the old LandscapeMountains exe).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from swarmsar.sim.airsim_client import airsim

META_PATH = Path(__file__).resolve().parents[2] / "unreal" / "maps" / "swarmsar_mountain_meta.json"
VICTIM_SEG_ID_BASE = 100  # victim i gets segmentation ID 100 + i; everything else stays 0
PARK_DISTANCE_M = 3000.0  # unused victims are parked far outside the search area


class GroundGrid:
    """Bilinear ground height (AirSim world NED z, metres) from the map meta file."""

    def __init__(self, meta: dict):
        self.step = float(meta["grid_step_m"])
        self.x0, self.y0 = (float(v) for v in meta["grid_origin_ned"])
        g = np.array([[np.nan if v is None else v for v in row] for row in meta["ground_z_ned"]], float)
        self.z = g
        self.n = g.shape[0]

    @classmethod
    def load(cls, path: Path = META_PATH) -> Optional["GroundGrid"]:
        try:
            return cls(json.loads(Path(path).read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError):
            return None

    def z_at(self, x: float, y: float) -> Optional[float]:
        fi, fj = (x - self.x0) / self.step, (y - self.y0) / self.step
        i, j = int(math.floor(fi)), int(math.floor(fj))
        if not (0 <= i < self.n - 1 and 0 <= j < self.n - 1):
            return None
        di, dj = fi - i, fj - j
        c = self.z[i:i + 2, j:j + 2]
        if np.isnan(c).any():
            return None
        return float(c[0, 0] * (1 - di) * (1 - dj) + c[1, 0] * di * (1 - dj)
                     + c[0, 1] * (1 - di) * dj + c[1, 1] * di * dj)


def sample_ground_positions(grid: GroundGrid, n: int, r_range: Tuple[float, float],
                            rng: np.random.Generator, max_rise_m: float = 4.0,
                            tries: int = 5000) -> List[Tuple[float, float]]:
    """``n`` (x, y) points in a ring around the base whose ground is within
    ``max_rise_m`` of the base height (valley floor), so drones at cruise altitude
    can see them without flying into the slopes."""
    out: List[Tuple[float, float]] = []
    for _ in range(tries):
        if len(out) == n:
            break
        d, a = rng.uniform(*r_range), rng.uniform(0, 2 * math.pi)
        x, y = d * math.cos(a), d * math.sin(a)
        z = grid.z_at(x, y)
        if z is not None and abs(z) <= max_rise_m:
            out.append((x, y))
    return out


class SceneController:
    """Victims, fog and time of day in the running AirSim map."""

    def __init__(self, client, grid: Optional[GroundGrid] = None):
        self.client = client
        self.grid = grid if grid is not None else GroundGrid.load()
        try:
            self.victim_actors: List[str] = sorted(client.simListSceneObjects("Victim_.*"))
        except Exception:
            self.victim_actors = []

    @property
    def available(self) -> bool:
        return bool(self.victim_actors) and self.grid is not None

    def place_victims(self, positions: Sequence[Tuple[float, float]], rng: np.random.Generator) -> List[str]:
        """Move one mannequin to each (x, y) on the ground (random heading), tag it
        for segmentation, and park the rest out of the search area. Returns the
        actor names used, in the same order as ``positions``."""
        if not self.available:
            return []
        used = []
        for k, name in enumerate(self.victim_actors):
            lying = name.endswith("lying")
            if k < len(positions):
                x, y = positions[k]
                z = self.grid.z_at(x, y)
                z = 0.0 if z is None else z
                yaw = float(rng.uniform(-math.pi, math.pi))
                # lying mannequins are rolled 90 deg about their feet; lift them 15 cm
                pose = airsim.Pose(airsim.Vector3r(x, y, z - (0.15 if lying else 0.0)),
                                   airsim.to_quaternion(0.0, math.pi / 2 if lying else 0.0, yaw))
                used.append(name)
            else:
                pose = airsim.Pose(airsim.Vector3r(PARK_DISTANCE_M + 10 * k, PARK_DISTANCE_M, 0.0),
                                   airsim.to_quaternion(0, 0, 0))
            self.client.simSetObjectPose(name, pose, True)
            self.client.simSetSegmentationObjectID(name, VICTIM_SEG_ID_BASE + k if k < len(positions) else 0, True)
        return used

    def set_fog(self, density: float) -> None:
        """Fog density 0 (clear) .. 1 (dense), via AirSim's weather system."""
        self.client.simEnableWeather(density > 0)
        self.client.simSetWeatherParameter(airsim.WeatherParameter.Fog, float(np.clip(density, 0, 1)))

    def set_time_of_day(self, hour: float, date: str = "2026-06-21") -> None:
        """Move the sun to ``hour`` (local, 0-24) and keep it there."""
        h = int(hour) % 24
        m = int(round((hour - int(hour)) * 60)) % 60
        self.client.simSetTimeOfDay(True, f"{date} {h:02d}:{m:02d}:00", True, 0.0, 60.0, False)

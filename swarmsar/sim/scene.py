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
        """Put the sun where it is at ``hour`` (local, 0-24).

        AirSim's ``simSetTimeOfDay`` has no effect in this map (measured: identical frame
        luminance at 12/18/20/23/02 h), so the map's Movable DirectionalLight is rotated
        directly. Elevation from a simple solar model (latitude 45 deg, equinox); below the
        horizon it is held at NIGHT_SUN_ELEVATION_DEG (frames get brighter again at -20 deg; the
        cause is untested)."""
        sun = self._sun()
        if sun is None:                                  # map without a movable sun: AirSim's own API
            h = int(hour) % 24
            m = int(round((hour - int(hour)) * 60)) % 60
            self.client.simSetTimeOfDay(True, f"{date} {h:02d}:{m:02d}:00", True, 0.0, 60.0, False)
            return
        ha = math.radians(15.0 * (hour - 12.0))          # hour angle
        elev = math.degrees(math.asin(math.cos(math.radians(SUN_LATITUDE_DEG)) * math.cos(ha)))
        if elev < 0:
            elev = NIGHT_SUN_ELEVATION_DEG
        azimuth = 180.0 + 15.0 * (hour - 12.0)           # light travels away from the sun
        pos = self.client.simGetObjectPose(sun).position
        self.client.simSetObjectPose(
            sun, airsim.Pose(pos, airsim.to_quaternion(math.radians(-elev), 0.0, math.radians(azimuth))), True)
        self.sun_elevation_deg = elev

    def _sun(self) -> Optional[str]:
        try:
            names = self.client.simListSceneObjects("DirectionalLight.*")
        except Exception:
            return None
        return names[0] if names else None

    # ── disaster scenarios (configs/scenarios.yaml) ─────────────────────────────────
    def _pool(self, prefix: str) -> List[str]:
        """Pool actor names (cached: the pools never change while the map runs). The RPC
        occasionally returns an empty list, so an empty answer is retried before trusting it."""
        cache = self.__dict__.setdefault("_pool_cache", {})
        if cache.get(prefix):
            return cache[prefix]
        names: List[str] = []
        for _ in range(3):
            try:
                names = sorted(self.client.simListSceneObjects(f"{prefix}_.*"))
            except Exception:
                names = []
            if names:
                break
        cache[prefix] = names
        return names

    def enable_occlusion(self) -> None:
        """Make every object block the segmentation and infrared cameras.

        Measured (2026-11-22): with ``InitMethod: None`` an object that was never given a
        segmentation ID does not occlude those images at all (a victim 3 m underground or
        behind a pine stayed visible); any ID, including 0, fixes it. Call before tagging
        victims and hot spots. Landscape grass was not tested."""
        if not getattr(self, "_occlusion_on", False):
            if not self.client.simSetSegmentationObjectID(".*", 0, True):
                raise RuntimeError("could not tag scene objects; segmentation would see through them")
            self._occlusion_on = True

    def _park(self, names: Sequence[str]) -> None:
        for k, name in enumerate(names):
            self.client.simSetObjectPose(
                name, airsim.Pose(airsim.Vector3r(-PARK_DISTANCE_M - 10 * k, -PARK_DISTANCE_M, -500.0),
                                  airsim.to_quaternion(0, 0, 0)), True)

    def _put(self, name: str, x: float, y: float, yaw: float, dz: float = 0.0) -> None:
        z = self.grid.z_at(x, y)
        z = 0.0 if z is None else z
        self.client.simSetObjectPose(name, airsim.Pose(airsim.Vector3r(x, y, z + dz),
                                                       airsim.to_quaternion(0.0, 0.0, yaw)), True)

    def place_victims_with_poses(self, positions: Sequence[Tuple[float, float]], poses: Sequence[str],
                                 rng: np.random.Generator) -> List[str]:
        """Like :meth:`place_victims`, but each victim's pose is drawn from ``poses``
        (``standing`` / ``lying``; the map has 5 mannequins of each)."""
        by_pose = {p: [a for a in self.victim_actors if a.endswith(p)] for p in ("standing", "lying")}
        unknown = set(poses) - set(by_pose)
        if unknown:
            raise ValueError(f"poses {sorted(unknown)} not available in the map (only standing, lying)")
        order: List[str] = []
        for _ in positions:
            pose = str(rng.choice(list(poses)))
            free = [a for a in by_pose[pose] if a not in order] or \
                   [a for p in poses for a in by_pose[p] if a not in order]
            order.append(free[0])
        rest = [a for a in self.victim_actors if a not in order]
        saved = self.victim_actors
        try:
            self.victim_actors = order + rest   # place_victims uses actors in this order
            return self.place_victims(positions, rng)
        finally:
            self.victim_actors = saved

    def apply_scenario(self, name: str, rng: np.random.Generator,
                       victims: Optional[Sequence[Tuple[float, float]]] = None,
                       calibration: Optional[dict] = None) -> dict:
        """Build scenario ``name`` around the given victim positions (world NED x, y).

        Sets time of day and fog (density from the *measured* visibility calibration),
        places the victims in the scenario's poses, puts canopy trees over/around them
        to reach a per-victim occlusion drawn from ``victim_occlusion`` (tree offset from
        the measured occlusion curve), moves fire/smoke emitters to ground points at
        least ``FIRE_MIN_VICTIM_DIST_M`` from every victim, and lays hot-spot discs with a
        non-victim "hot" segmentation ID. Unused pool actors are parked.

        Returns the scene ground truth (for building labels / analysis only; detection
        must never use it).
        """
        from swarmsar.env.scenarios import load_specs  # local: keeps sim importable alone

        specs = load_specs()
        if name not in specs:
            raise ValueError(f"unknown scenario {name!r}; defined: {sorted(specs)}")
        spec = specs[name]
        cal = calibration if calibration is not None else load_calibration()
        if not self.available:
            raise RuntimeError("the running map has no victim actors / ground grid")
        victims = list(victims or [])
        self.enable_occlusion()
        info: dict = {"scenario": name, "victims": [], "fires": [], "hot_spots": [], "trees": []}

        self.set_time_of_day(float(spec["time_of_day_h"]))
        vis = float(spec["visibility_m"])
        density = 0.0 if vis >= CLEAR_VISIBILITY_M else fog_density_for_visibility(vis, cal)
        self.set_fog(density)
        info["fog_density"] = density

        actors = self.place_victims_with_poses(victims, spec["victim_poses"], rng)
        # In scenarios victims get the measured "warm" IDs (IR >= threshold); the default
        # path without a scenario keeps VICTIM_SEG_ID_BASE.
        base = int(cal.get("victim_seg_id_base", VICTIM_SEG_ID_BASE))
        for k, actor in enumerate(actors):
            self.client.simSetSegmentationObjectID(actor, base + k, True)

        # trees: canopy over each victim at the offset giving the drawn occlusion
        trees, used_trees = self._pool("ScenarioTree"), 0
        occ_lo, occ_hi = (float(v) for v in spec["victim_occlusion"])
        cover = spec.get("tree_cover", "none")
        for k, ((vx, vy), actor) in enumerate(zip(victims, actors, strict=False)):
            occ = float(rng.uniform(occ_lo, occ_hi)) if occ_hi > 0 else 0.0
            rec = {"actor": actor, "x": vx, "y": vy, "pose": actor.rsplit("_", 1)[-1],
                   "occlusion_target": occ, "seg_id": base + k}
            if occ > 0 and used_trees < len(trees):
                off = tree_offset_for_occlusion(occ, cal)
                a = rng.uniform(0, 2 * math.pi)
                tx, ty, tyaw = vx + off * math.cos(a), vy + off * math.sin(a), float(rng.uniform(-math.pi, math.pi))
                self._put(trees[used_trees], tx, ty, tyaw)
                info["trees"].append({"actor": trees[used_trees], "x": tx, "y": ty, "yaw": tyaw, "victim": k, "canopy": True})
                used_trees += 1
                rec["canopy_offset_m"] = off
            n_around = {"dense": 3, "sparse": 1}.get(cover, 0)
            for _ in range(n_around):
                if used_trees >= len(trees):
                    break
                d, a = rng.uniform(*AROUND_TREE_DIST_M), rng.uniform(0, 2 * math.pi)
                tx, ty, tyaw = vx + d * math.cos(a), vy + d * math.sin(a), float(rng.uniform(-math.pi, math.pi))
                self._put(trees[used_trees], tx, ty, tyaw)
                info["trees"].append({"actor": trees[used_trees], "x": tx, "y": ty, "yaw": tyaw, "victim": k, "canopy": False})
                used_trees += 1
            info["victims"].append(rec)
        self._park(trees[used_trees:])

        # fire + smoke emitters >= 25 m from every victim, on the ground
        fires, smokes = self._pool("ScenarioFire"), self._pool("ScenarioSmoke")
        n_fire = int(spec.get("fire_sources", 0))
        if n_fire > min(len(fires), len(smokes)):
            raise RuntimeError(f"map has {min(len(fires), len(smokes))} fire emitters, scenario needs {n_fire}")
        for k, (x, y) in enumerate(self._ground_points(n_fire, victims, FIRE_MIN_VICTIM_DIST_M, rng)):
            self._put(fires[k], x, y, 0.0)
            self._put(smokes[k], x, y, 0.0, dz=-2.0)
            info["fires"].append({"x": x, "y": y})
        self._park(fires[n_fire:])
        self._park(smokes[n_fire:])

        # hot spots: burnt-ground discs with a non-victim hot segmentation ID
        hots = self._pool("ScenarioHotSpot")
        n_hot = int(spec.get("hot_spots", 0))
        if n_hot > len(hots):
            raise RuntimeError(f"map has {len(hots)} hot-spot discs, scenario needs {n_hot}")
        hot_id = int(cal["hot_spot_seg_id"]) if n_hot else None
        for k, (x, y) in enumerate(self._ground_points(n_hot, victims, HOT_SPOT_MIN_VICTIM_DIST_M, rng)):
            self._put(hots[k], x, y, rng.uniform(-math.pi, math.pi), dz=-0.02)
            self.client.simSetSegmentationObjectID(hots[k], hot_id, True)
            info["hot_spots"].append({"x": x, "y": y, "seg_id": hot_id})
        for name_ in hots[n_hot:]:
            self.client.simSetSegmentationObjectID(name_, 0, True)
        self._park(hots[n_hot:])
        return info

    def _ground_points(self, n: int, avoid: Sequence[Tuple[float, float]], min_dist: float,
                       rng: np.random.Generator, r_range: Tuple[float, float] = (20.0, 150.0)) -> List[Tuple[float, float]]:
        pts: List[Tuple[float, float]] = []
        for _ in range(5000):
            if len(pts) == n:
                break
            d, a = rng.uniform(*r_range), rng.uniform(0, 2 * math.pi)
            x, y = d * math.cos(a), d * math.sin(a)
            if self.grid.z_at(x, y) is None:
                continue
            if all(math.hypot(x - vx, y - vy) >= min_dist for vx, vy in avoid):
                pts.append((x, y))
        if len(pts) < n:
            raise RuntimeError(f"could only find {len(pts)} of {n} ground points >= {min_dist} m from victims")
        return pts


# ── scenario constants and measured calibration ─────────────────────────────────────
CLEAR_VISIBILITY_M = 2000.0           # scenarios.yaml uses 2000 m for "no haze"
FIRE_MIN_VICTIM_DIST_M = 25.0         # scenarios.yaml: fire >= 25 m from any victim
HOT_SPOT_MIN_VICTIM_DIST_M = 10.0
AROUND_TREE_DIST_M = (4.0, 9.0)       # extra trees near each victim (dense / sparse cover)
FOREST_CLEARANCE_M = 10.0             # forest capture flies this far above the measured tree top
SUN_LATITUDE_DEG = 45.0
NIGHT_SUN_ELEVATION_DEG = -5.0        # mean lum 3.6; 2 deg gave 3.0 and -20 deg 16.6 (cause of the rise untested)
CALIBRATION_PATH = Path(__file__).resolve().parents[2] / "unreal" / "maps" / "scenario_calibration.json"


def load_calibration(path: Path = CALIBRATION_PATH) -> dict:
    """Measured mappings written by ``scripts/calibrate_scenarios.py``."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise RuntimeError(f"no scenario calibration at {path}; run scripts/calibrate_scenarios.py") from exc


def fog_density_for_visibility(visibility_m: float, cal: dict) -> float:
    """Inverse of the measured density -> visibility curve (log-linear interpolation)."""
    d = np.asarray(cal["fog"]["density"], float)
    v = np.asarray(cal["fog"]["visibility_m"], float)
    order = np.argsort(v)                                   # visibility falls as density rises
    return float(np.interp(math.log(visibility_m), np.log(v[order]), d[order]))


def tree_offset_for_occlusion(occlusion: float, cal: dict) -> float:
    """Horizontal tree-to-victim offset (m) whose measured occlusion is ``occlusion``."""
    off = np.asarray(cal["tree_occlusion"]["offset_m"], float)
    occ = np.asarray(cal["tree_occlusion"]["occlusion"], float)
    order = np.argsort(occ)
    return float(np.interp(occlusion, occ[order], off[order]))

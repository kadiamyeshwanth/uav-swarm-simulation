import numpy as np

from swarmsar.sim.scene import META_PATH, GroundGrid, SceneController, sample_ground_positions


def _grid():
    meta = {"grid_step_m": 10.0, "grid_origin_ned": [-50.0, -50.0],
            "ground_z_ned": [[float(-(i + j)) for j in range(11)] for i in range(11)]}
    return GroundGrid(meta)


def test_bilinear_ground_height():
    g = _grid()
    assert g.z_at(-50, -50) == 0.0
    assert abs(g.z_at(-45, -50) - (-0.5)) < 1e-9   # halfway between rows 0 and 1
    assert g.z_at(1000, 0) is None                 # outside the grid


def test_samples_stay_on_flat_ground():
    g = _grid()
    pts = sample_ground_positions(g, 5, (5.0, 60.0), np.random.default_rng(0), max_rise_m=4.0)
    assert len(pts) == 5
    assert all(abs(g.z_at(x, y)) <= 4.0 for x, y in pts)


def test_repo_meta_loads():
    g = GroundGrid.load(META_PATH)
    assert g is not None and g.n > 100
    assert abs(g.z_at(0.0, 0.0)) < 2.0  # base sits on the ground


class _NoVictimsClient:
    def simListSceneObjects(self, regex):
        return []


def test_scene_without_victims_fails_soft():
    s = SceneController(_NoVictimsClient(), grid=_grid())
    assert not s.available
    assert s.place_victims([(1.0, 2.0)], np.random.default_rng(0)) == []


# ── apply_scenario ─────────────────────────────────────────────────────────────────
import math  # noqa: E402

import pytest  # noqa: E402

from swarmsar.env.scenarios import load_specs  # noqa: E402
from swarmsar.sim.scene import (VICTIM_SEG_ID_BASE, fog_density_for_visibility,  # noqa: E402
                                tree_offset_for_occlusion)

CAL = {"fog": {"density": [0.05, 0.1, 0.2, 0.5], "visibility_m": [400.0, 150.0, 60.0, 20.0]},
       "tree_occlusion": {"offset_m": [0.0, 1.0, 2.0, 4.0], "occlusion": [0.9, 0.7, 0.4, 0.0]},
       "hot_spot_seg_id": 255, "victim_seg_id_base": 200}


class _PoolClient:
    """Records the scene calls apply_scenario makes."""

    def __init__(self):
        self.objects = ([f"Victim_{i:02d}_{'lying' if i % 2 else 'standing'}" for i in range(10)]
                        + [f"ScenarioTree_{i:02d}" for i in range(40)]
                        + [f"ScenarioFire_{i:02d}" for i in range(8)] + [f"ScenarioSmoke_{i:02d}" for i in range(8)]
                        + [f"ScenarioHotSpot_{i:02d}" for i in range(10)])
        self.poses, self.seg, self.fog, self.tod = {}, {}, None, None

    def simListSceneObjects(self, regex):
        import re
        return [o for o in self.objects if re.fullmatch(regex, o)]

    def simSetObjectPose(self, name, pose, teleport=True):
        self.poses[name] = (pose.position.x_val, pose.position.y_val)

    def simSetSegmentationObjectID(self, name, sid, is_regex=False):
        if name == ".*":
            self.tag_all_calls = getattr(self, "tag_all_calls", 0) + 1
            assert not any(v for v in self.seg.values()), "tag everything before victims / hot spots"
        self.seg[name] = sid
        return True

    def simEnableWeather(self, on):
        pass

    def simSetWeatherParameter(self, param, val):
        self.fog = val

    def simSetTimeOfDay(self, *args):
        self.tod = args[1]


def _flat_grid():
    return GroundGrid({"grid_step_m": 10.0, "grid_origin_ned": [-500.0, -500.0],
                       "ground_z_ned": [[0.0] * 101 for _ in range(101)]})


def test_calibration_inverses():
    assert abs(fog_density_for_visibility(60.0, CAL) - 0.2) < 1e-9
    assert abs(tree_offset_for_occlusion(0.4, CAL) - 2.0) < 1e-9


@pytest.mark.parametrize("name", ["clear", "forest", "smoke", "night", "fire"])
def test_apply_scenario_follows_yaml(name):
    spec = load_specs()[name]
    c = _PoolClient()
    s = SceneController(c, grid=_flat_grid())
    victims = [(30.0, 0.0), (-40.0, 20.0), (10.0, -60.0)]
    info = s.apply_scenario(name, np.random.default_rng(1), victims=victims, calibration=CAL)
    assert c.tag_all_calls == 1            # everything occludes; done before any victim is tagged
    assert c.tod.endswith(f"{int(spec['time_of_day_h']):02d}:00:00")
    assert (c.fog == 0.0) if spec["visibility_m"] >= 2000 else (c.fog > 0)
    assert len(info["victims"]) == 3
    assert {v["pose"] for v in info["victims"]} <= set(spec["victim_poses"])
    lo, hi = spec["victim_occlusion"]
    assert all(lo <= v["occlusion_target"] <= hi for v in info["victims"])
    for v in info["victims"]:   # the reported ID is the one actually set in the sim
        assert c.seg[v["actor"]] == v["seg_id"] >= 200
    assert len(info["fires"]) == spec["fire_sources"]
    for f in info["fires"]:
        assert min(math.hypot(f["x"] - x, f["y"] - y) for x, y in victims) >= 25.0
    assert len(info["hot_spots"]) == spec["hot_spots"]
    for h in info["hot_spots"]:
        assert h["seg_id"] == 255 and h["seg_id"] not in {v["seg_id"] for v in info["victims"]}
    used_hot = sum(1 for k, v in c.seg.items() if k.startswith("ScenarioHotSpot") and v == 255)
    assert used_hot == spec["hot_spots"]


def test_unknown_scenario_rejected():
    s = SceneController(_PoolClient(), grid=_flat_grid())
    with pytest.raises(ValueError):
        s.apply_scenario("volcano", np.random.default_rng(0), victims=[(30.0, 0.0)], calibration=CAL)


class _SunClient(_PoolClient):
    def __init__(self):
        super().__init__()
        self.objects.append("DirectionalLight_1")
        self.sun_q = None

    def simGetObjectPose(self, name):
        from swarmsar.sim.airsim_client import airsim
        return airsim.Pose(airsim.Vector3r(0, 0, 0), airsim.to_quaternion(0, 0, 0))

    def simSetObjectPose(self, name, pose, teleport=True):
        super().simSetObjectPose(name, pose, teleport)
        if name.startswith("DirectionalLight"):
            self.sun_q = pose.orientation


def test_time_of_day_rotates_the_sun():
    from swarmsar.sim.scene import NIGHT_SUN_ELEVATION_DEG
    c = _SunClient()
    s = SceneController(c, grid=_flat_grid())
    s.set_time_of_day(12.0)
    assert abs(s.sun_elevation_deg - 45.0) < 1e-6
    s.set_time_of_day(23.0)                       # below the horizon -> measured darkest setting
    assert s.sun_elevation_deg == NIGHT_SUN_ELEVATION_DEG
    assert c.tod is None                          # AirSim's simSetTimeOfDay not used when the sun is movable

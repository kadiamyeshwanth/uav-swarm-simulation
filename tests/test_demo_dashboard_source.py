"""AirSimSource of the live dashboard: spawn offsets are added to drone-local poses (fake client, no simulator)."""
import json
import math
import queue

import pytest
from types import SimpleNamespace as NS

from swarmsar.ui import demo_dashboard as dd

SETTINGS = {"Vehicles": {"Drone1": {"X": 0, "Y": 0}, "Drone2": {"X": 3, "Y": 3, "Z": 0}, "Drone3": {}}}


class FakeClient:
    def __init__(self, local):
        self.local = local

    def getSettingsString(self):
        return json.dumps(SETTINGS)

    def simGetVehiclePose(self, n):
        x, y = self.local[n]
        return NS(position=NS(x_val=x, y_val=y, z_val=-25.0))

    def getMultirotorState(self, vehicle_name):
        return NS(kinematics_estimated=NS(linear_velocity=NS(x_val=0.0, y_val=0.0)))

    def simGetCollisionInfo(self, vehicle_name):
        return NS(has_collided=False, time_stamp=0)

    def simGetImages(self, *a, **k):
        raise RuntimeError("no camera in the test")


def make_source(local, victim, radius=1.0):
    s = dd.AirSimSource.__new__(dd.AirSimSource)
    s.c = FakeClient(local)
    s.names = ["Drone1", "Drone2", "Drone3"]
    s.v = [[victim[0], victim[1], False]]
    s.R, s.area, s.cells, s.t0 = radius, 160.0, set(), 0.0
    s.coll_seen = {n: 0 for n in s.names}
    s.coll, s.conf, s.cam_i = 0, [], 0
    s.fog_density, s.scene, s.cmds = 0.218, None, queue.Queue()
    s.spawn = dd.spawn_offsets(s.c)
    s.asim = NS()
    s.mission_started, s.reset_flag = None, False
    return s


@pytest.fixture(autouse=True)
def no_mission_file(monkeypatch):
    monkeypatch.setattr(dd, "_read_mission", lambda: None)   # never read a real outputs/demo_control file in tests


def test_spawn_offsets_parsed_with_defaults():
    off = dd.spawn_offsets(FakeClient({}))
    assert off == {"Drone1": (0.0, 0.0), "Drone2": (3.0, 3.0), "Drone3": (0.0, 0.0)}


def test_spawn_offsets_failure_gives_no_offsets():
    class Bad:
        def getSettingsString(self):
            raise RuntimeError("rpc")
    assert dd.spawn_offsets(Bad()) == {}


def test_offset_applied_to_position_and_distance_rule():
    # Drone2 sits at local (0, 0) = world (3, 3); the victim is at world (3, 3).
    s = make_source({"Drone1": (50.0, 50.0), "Drone2": (0.0, 0.0), "Drone3": (80.0, 80.0)}, (3.0, 3.0), radius=1.0)
    snap = s.poll()
    assert (snap["drones"]["Drone2"]["x"], snap["drones"]["Drone2"]["y"]) == (3.0, 3.0)
    assert snap["victims"][0][2] is True
    assert s.conf[0]["drone"] == "Drone2" and s.conf[0]["dist"] < 1e-9


def test_without_offset_the_same_drone_would_miss_the_victim():
    # Drone1 has zero offset: local (0,0) is 4.24 m from the victim, outside a 1 m rule.
    s = make_source({"Drone1": (0.0, 0.0), "Drone2": (50.0, 50.0), "Drone3": (80.0, 80.0)}, (3.0, 3.0), radius=1.0)
    snap = s.poll()
    assert snap["victims"][0][2] is False
    assert math.isclose(math.hypot(3.0, 3.0), 4.2426, abs_tol=1e-3)


def _png(color, size=(64, 48)):
    import io

    from PIL import Image
    b = io.BytesIO()
    Image.new("RGB", size, color).save(b, "PNG")
    return b.getvalue()


class CamClient(FakeClient):
    def __init__(self, local):
        super().__init__(local)
        self.requests = []

    def simGetImages(self, reqs, vehicle_name):
        self.requests.append(([r[1] for r in reqs], vehicle_name))
        return [NS(image_data_uint8=_png((10 * (i + 1), 20, 30))) for i, _ in enumerate(reqs)]


def _cam_source():
    s = make_source({"Drone1": (0.0, 0.0), "Drone2": (1.0, 1.0), "Drone3": (2.0, 2.0)}, (500.0, 500.0))
    s.c = CamClient({"Drone1": (0.0, 0.0), "Drone2": (1.0, 1.0), "Drone3": (2.0, 2.0)})
    s.asim = NS(ImageRequest=lambda cam, typ, a, b: (cam, typ), ImageType=NS(Scene="scene", Infrared="ir"))
    s.cam_mode = "rgb"
    return s


def test_camera_modes_request_the_right_image_types():
    s = _cam_source()
    f = s._frame()
    assert s.c.requests[-1] == (["scene"], "Drone1") and f["Drone1"].size == (400, 300)
    s.set_camera("thermal")
    f = s._frame()
    assert s.c.requests[-1] == (["ir"], "Drone2") and f["Drone2"].size == (400, 300)
    s.set_camera("both")
    f = s._frame()
    assert s.c.requests[-1] == (["scene", "ir"], "Drone3") and f["Drone3"].size == (640, 240)
    s.set_camera("nonsense")   # ignored
    assert s.cam_mode == "both"


def test_thermal_colour_keeps_size_and_is_not_blank():
    from PIL import Image
    im = Image.new("RGB", (32, 24), (0, 0, 0))
    im.putpixel((5, 5), (200, 200, 200))
    out = dd.thermal_colour(im)
    assert out.size == (32, 24) and out.getpixel((5, 5)) != out.getpixel((0, 0))


def test_new_mission_record_clears_counts_and_takes_new_victims(monkeypatch):
    s = make_source({"Drone1": (0.0, 0.0), "Drone2": (50.0, 50.0), "Drone3": (80.0, 80.0)}, (0.0, 0.0), radius=1.0)
    snap = s.poll()                       # no record yet: Drone1 confirms the victim at (0, 0)
    assert snap["victims"][0][2] is True and s.conf and not snap["reset"]
    s.coll = 3
    rec = {"run": 2, "seed": 5, "started": 1000.0, "victims": [[10.0, 20.0], [30.0, 40.0]]}
    monkeypatch.setattr(dd, "_read_mission", lambda: rec)
    snap = s.poll()
    assert snap["reset"] is True and s.mission_started == 1000.0
    assert [v[:2] for v in snap["victims"]] == [(10.0, 20.0), (30.0, 40.0)] and not any(v[2] for v in snap["victims"])
    assert s.conf == [] and snap["collisions"] == 0
    assert any("Mission restarted (run 2" in e for e in snap["events"])
    assert s.poll()["reset"] is False     # the same record again does nothing


def test_unchanged_record_is_ignored(monkeypatch):
    s = make_source({"Drone1": (50.0, 50.0), "Drone2": (60.0, 60.0), "Drone3": (80.0, 80.0)}, (0.0, 0.0))
    s.mission_started = 5.0
    monkeypatch.setattr(dd, "_read_mission", lambda: {"run": 1, "seed": 5, "started": 5.0, "victims": [[1.0, 1.0]]})
    snap = s.poll()
    assert snap["reset"] is False and snap["victims"][0][:2] == (0.0, 0.0)


def test_restart_request_writes_the_handshake_file(tmp_path, monkeypatch):
    from swarmsar import demo_control
    monkeypatch.setattr(demo_control, "control_dir", lambda: tmp_path)
    s = make_source({"Drone1": (0.0, 0.0)}, (0.0, 0.0))
    s.request_restart()
    assert (tmp_path / "restart.request").exists()

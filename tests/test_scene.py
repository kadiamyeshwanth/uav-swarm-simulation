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

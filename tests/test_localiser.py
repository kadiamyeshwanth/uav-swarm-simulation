"""Tests for swarmsar.fusion.localiser (least-squares bearing intersection)."""

import math

import numpy as np
import pytest

from swarmsar.fusion import localise_from_bearings, pixel_to_bearing


def _bearing(p, t):
    return math.atan2(t[1] - p[1], t[0] - p[0])


def test_two_drones_exact():
    target = (10.0, 5.0)
    drones = [(0.0, 0.0, -10.0), (0.0, 12.0, -10.0)]
    res = localise_from_bearings(drones, [_bearing(d, target) for d in drones])
    assert res.xy == pytest.approx(target, abs=1e-9)
    assert res.residual_rms == pytest.approx(0.0, abs=1e-9)
    assert res.all_in_front and res.n_bearings == 2


def test_many_drones_noise_free_and_noisy():
    rng = np.random.default_rng(1)
    target = (-7.0, 22.0)
    drones = [(rng.uniform(-30, 30), rng.uniform(-30, 30)) for _ in range(5)]
    exact = localise_from_bearings(drones, [_bearing(d, target) for d in drones])
    assert exact.xy == pytest.approx(target, abs=1e-8)

    errs = []
    for _ in range(200):
        noisy = [_bearing(d, target) + rng.normal(0, math.radians(2)) for d in drones]
        r = localise_from_bearings(drones, noisy)
        errs.append(math.hypot(r.x - target[0], r.y - target[1]))
        assert r.residual_rms > 0
    assert np.median(errs) < 2.0   # 2° noise at ~30 m ranges → ~1 m-level error


def test_known_inconsistent_residual():
    # Three lines: x = 0 (bearing north from (0,-5)), y = 0 (bearing east from (-5,0)),
    # and y = 2 (bearing east from (-5, 2)). LS point is (0, 1), each y-line 1 m away.
    res = localise_from_bearings([(0, -5), (-5, 0), (-5, 2)], [0.0 + math.pi / 2, 0.0, 0.0])
    # bearing pi/2 from (0,-5) points +Y → the line x = 0
    assert res.xy == pytest.approx((0.0, 1.0), abs=1e-9)
    assert res.residual_rms == pytest.approx(math.sqrt(2 / 3), abs=1e-9)
    assert res.distances == pytest.approx([0.0, 1.0, 1.0], abs=1e-9)


def test_weights_pull_estimate():
    pos, brg = [(0, -5), (-5, 0), (-5, 2)], [math.pi / 2, 0.0, 0.0]
    res = localise_from_bearings(pos, brg, weights=[1, 1, 3])
    assert res.y == pytest.approx(1.5)


def test_behind_drone_flagged():
    # Drone 2 looks away from the intersection point.
    res = localise_from_bearings([(0, 0), (10, 10)], [0.0, math.pi / 2])
    assert res.xy == pytest.approx((10.0, 0.0))
    assert not res.all_in_front and res.ranges[1] < 0


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        localise_from_bearings([(0, 0)], [0.0])
    with pytest.raises(ValueError):
        localise_from_bearings([(0, 0), (1, 1)], [0.0])
    with pytest.raises(ValueError, match="parallel"):
        localise_from_bearings([(0, 0), (0, 5)], [0.3, 0.3 + math.pi])   # same line direction
    with pytest.raises(ValueError):
        localise_from_bearings([(0, 0), (0, 5)], [0.0, 1.0], weights=[0, 0])


def test_pixel_to_bearing():
    assert pixel_to_bearing(320, 640, 90, 0.0) == pytest.approx(0.0)
    assert pixel_to_bearing(640, 640, 90, 0.0) == pytest.approx(math.pi / 4)
    assert pixel_to_bearing(0, 640, 90, math.pi / 2) == pytest.approx(math.pi / 4)
    assert pixel_to_bearing(640, 640, 90, math.pi) == pytest.approx(-3 * math.pi / 4)

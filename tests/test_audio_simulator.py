"""AudioSimulator: the env-facing wrapper around the real audio pipeline."""

import math
import time

import numpy as np

from swarmsar.perception.audio.doa import angle_error_deg
from swarmsar.perception.audio.simulator import AudioSimulator


def _sim(**kw):
    return AudioSimulator(acoustic_radius=60.0, noise_std_deg=5.0, seed=kw.pop("seed", 7), **kw)


def test_nothing_heard_far_away_and_no_false_alarms():
    a = _sim()
    a.set_survivor_positions([(500.0, 0.0)])
    hits = sum(a.detect_doa(0.0, 0.0)[0] for _ in range(100))
    assert hits <= 2                      # noise-only false alarm rate <= 2 % of steps
    a.set_survivor_positions([])
    assert sum(a.detect_doa(0.0, 0.0)[0] for _ in range(100)) <= 2


def test_doa_points_at_source_when_close():
    a = _sim()
    a.set_survivor_positions([(0.0, 20.0)])          # due +y -> bearing +90 deg
    errs = []
    for _ in range(60):
        detected, doa = a.detect_doa(0.0, 0.0)
        if detected:
            errs.append(angle_error_deg(doa, math.pi / 2))
    assert len(errs) >= 50
    assert np.median(errs) < 5.0


def test_doa_is_returned_in_world_frame_for_rotated_body():
    a = _sim()
    a.set_survivor_positions([(-15.0, 0.0)])         # bearing 180 deg in the world
    errs = [angle_error_deg(doa, math.pi)
            for det, doa in (a.detect_doa(0.0, 0.0, yaw=1.0) for _ in range(40)) if det]
    assert len(errs) >= 30 and np.median(errs) < 5.0


def test_range_estimate_tracks_distance_but_is_not_ground_truth():
    a = _sim()
    a.set_survivor_positions([(0.0, 0.0)])
    for true_r in (5.0, 15.0, 30.0):
        est = [a.get_range_estimate() for _ in range(80) if a.detect_doa(true_r, 0.0)[0]]
        est = np.array(est)
        assert len(est) > 50
        assert abs(np.median(est) - true_r) / true_r < 0.3
        assert np.std(est) > 0.01 * true_r


def test_rescued_victim_stops_emitting():
    a = _sim()
    a.set_survivor_positions([(10.0, 0.0)])
    assert sum(a.detect_doa(0.0, 0.0)[0] for _ in range(10)) >= 8
    a.set_survivor_positions([])
    assert sum(a.detect_doa(0.0, 0.0)[0] for _ in range(10)) <= 1


def test_snippet_and_telemetry_are_serialisable():
    import json
    a = _sim()
    a.set_survivor_positions([(10.0, 5.0)])
    a.detect_doa(0.0, 0.0)
    json.dumps(a.get_audio_snippet())
    json.dumps(a.get_telemetry())


def test_step_budget_five_drones():
    a = _sim()
    a.set_survivor_positions([(10.0, 10.0), (-30.0, 20.0), (50.0, -40.0)])
    rng = np.random.default_rng(0)
    a.detect_doa(0.0, 0.0)                            # warm-up (caches)
    t0 = time.perf_counter()
    for _ in range(10):
        for _ in range(5):
            a.detect_doa(*rng.uniform(-60, 60, 2))
    per_step_ms = (time.perf_counter() - t0) / 10 * 1000
    # budget is 50 ms; allow head-room for a loaded CI machine
    assert per_step_ms < 100.0, per_step_ms

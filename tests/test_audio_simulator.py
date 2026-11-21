import math

import numpy as np
import pytest

from swarmsar.perception.audio.simulator import AudioSimulator


@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(1234)


def test_nothing_heard_beyond_acoustic_radius():
    a = AudioSimulator(acoustic_radius=60.0)
    a.set_survivor_positions([(100.0, 0.0)])
    detected, _ = a.detect_doa(0.0, 0.0)
    assert not detected
    assert a.get_range_estimate() == math.inf


def test_doa_points_at_source_when_close():
    a = AudioSimulator(acoustic_radius=60.0, noise_std_deg=5.0)
    a.set_survivor_positions([(0.0, 20.0)])    # due +y → bearing +90°
    errors = []
    for _ in range(200):
        detected, doa = a.detect_doa(0.0, 0.0)
        assert detected
        errors.append(abs(math.degrees(doa) - 90.0))
    assert np.mean(errors) < 5.0


def test_range_estimate_tracks_distance_but_is_not_ground_truth():
    a = AudioSimulator(acoustic_radius=60.0)
    a.set_survivor_positions([(0.0, 0.0)])
    for true_r in (5.0, 15.0, 30.0):
        est = []
        for _ in range(200):
            if a.detect_doa(true_r, 0.0)[0]:
                est.append(a.get_range_estimate())
        est = np.array(est)
        assert len(est) > 150
        # unbiased-ish within 25 %, with real spread (not a copy of the true value)
        assert abs(np.median(est) - true_r) / true_r < 0.25
        assert np.std(est) > 0.01 * true_r


def test_rescued_victim_stops_emitting():
    a = AudioSimulator(acoustic_radius=60.0)
    a.set_survivor_positions([(10.0, 0.0)])
    assert a.detect_doa(0.0, 0.0)[0]
    a.set_survivor_positions([])
    assert not a.detect_doa(0.0, 0.0)[0]

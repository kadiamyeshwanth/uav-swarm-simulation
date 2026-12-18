"""Scenario background noise: clear/None/night must reproduce the baseline exactly."""

import numpy as np
import pytest

from swarmsar.perception.audio.background import (added_background_power, background_noise,
                                                  load_scenario)
from swarmsar.perception.audio.simulator import AudioSimulator

INF = float("inf")
# Output of the baseline AudioSimulator (commit fd22afb) for seed 11 and the path below.
GOLDEN = [(True, 0.06981317007977328, 31.26332031186775, 1.0234274873879374), (True, 0.03490658503988664, 30.517575264690223, -0.19677803520540024), (True, 2.3387411976724017, 24.45288470671986, 3.3171316214004616), (True, -0.2094395102393194, 16.54325694876111, 7.488331425512146), (True, -0.41887902047863923, 25.348443624911436, 2.963984398778801), (True, -0.6283185307179586, 17.11575336494116, 5.098075893378101), (True, -0.8726646259971647, 24.942905980458384, 3.372676174968217), (True, -1.1693705988362009, 10.36212214535135, 9.946125395061506), (True, 2.897246558310587, 28.68457206245716, 0.7677736469351941), (False, 0.0, INF, 1.4751515668034227), (True, -1.8500490071139892, 23.245949021364872, 3.3960977128473453), (True, 0.6108652381980155, 42.055887905506225, 0.5050665651482915)]


def _run(scenario):
    kw = {} if scenario == "omit" else {"scenario": scenario}
    a = AudioSimulator(acoustic_radius=60.0, noise_std_deg=5.0, seed=11, **kw)
    a.set_survivor_positions([(12.0, -7.0), (-40.0, 25.0), (80.0, 60.0)])
    out = []
    for k in range(12):
        d, doa = a.detect_doa(-30 + 5 * k, 3.0 * k - 10)
        out.append((d, doa, a.get_range_estimate(), a.get_snr_db()))
    return out


@pytest.mark.parametrize("scenario", ["omit", None, "clear", "night"])
def test_baseline_bit_identical(scenario):
    assert _run(scenario) == GOLDEN


def test_louder_scenarios_add_noise_and_change_output():
    a = AudioSimulator(seed=1, scenario="fire")
    assert a.background_power > 10 * AudioSimulator(seed=1, scenario="smoke").background_power > 0
    assert _run("fire") != GOLDEN


def test_background_level_and_types():
    rng = np.random.default_rng(0)
    for name in ("forest", "smoke", "fire"):
        cfg = load_scenario(name)
        p = added_background_power(name, amp_1m=44.5)
        x = background_noise(8192, cfg["background_noise_type"], p, rng)
        assert x.shape == (4, 8192)
        # components are independent and each scaled to its share; the sum matches on average
        assert abs(np.mean(x ** 2) / p - 1) < 0.25


def test_fire_crackle_is_impulsive():
    x = background_noise(16000, "fire_crackle", 1.0, np.random.default_rng(3))
    hp = np.diff(x[0])
    kurt = np.mean(hp ** 4) / np.mean(hp ** 2) ** 2
    assert kurt > 6.0          # Gaussian noise would give 3

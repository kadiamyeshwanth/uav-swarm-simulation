"""Results statistics: training seeds must not count as extra samples; tests are paired."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import make_tables as mt  # noqa: E402

from swarmsar.agents.baselines import lawnmower_waypoints, make_baseline  # noqa: E402


def _df():
    rng = np.random.default_rng(0)
    base = rng.uniform(20, 60, 30)
    rows = []
    for s in range(30):
        rows.append(("lawnmower", float("nan"), "", s, base[s]))
        for ts in range(3):
            rows.append(("gnn_ppo", ts, "x.pt", s, base[s] - 5 + ts))
    df = pd.DataFrame(rows, columns=["method", "train_seed", "checkpoint", "seed", "time_to_all_rescued_s"])
    df["n_drones"] = 5
    return df


def test_training_seeds_are_averaged_per_episode():
    e = mt.per_episode(_df())
    assert (e.groupby("method").size() == 30).all()


def test_tests_are_paired_with_n_equal_to_episodes():
    t = mt.tests_vs(_df())
    assert len(t) == 1 and t.n_pairs[0] == 30
    assert t["diff"][0] == pytest.approx(-4.0)
    assert t.diff_lo[0] == pytest.approx(-4.0) and t.diff_hi[0] == pytest.approx(-4.0)


def test_lawnmower_spacing_and_speed_are_configurable():
    assert len(lawnmower_waypoints(5, 140.0, 50.0)[2]) < len(lawnmower_waypoints(5, 140.0, 10.0)[2])
    m = make_baseline("lawnmower", spacing=50.0, speed=15.0)
    assert (m.spacing, m.speed) == (50.0, 15.0)


@pytest.mark.parametrize("name,params", [("lawnmower", {"spacing": 50.0, "speed": 15.0}), ("greedy", {"speed": 12.0})])
def test_baseline_episodes_do_not_depend_on_obs_extras(name, params):
    from swarmsar.env.fast_env import FastEnv
    from swarmsar.evaluation import env_config_for, make_method, run_episode

    res = []
    for extras in (True, False):
        m = make_method(name, params=params)
        env = FastEnv(env_config_for(m, {"n_victims": 5, "acoustic_radius": 25.0, "victim_radius": [10.0, 135.0],
                                         "n_drones": 3, "obs_extras": extras}))
        res.append([repr(run_episode(env, m, s)) for s in (5000, 5001)])
    assert res[0] == res[1]


def test_jobcache_resumes_and_refuses_partial(tmp_path):
    from swarmsar import jobcache

    a, b = (jobcache.job_path(tmp_path, ("x", i)) for i in (1, 2))
    assert a != b
    assert jobcache.run_cached(a, lambda: [{"v": 0.1 + 0.2}]) is True
    assert jobcache.run_cached(a, lambda: pytest.fail("must not rerun")) is False
    with pytest.raises(RuntimeError):
        jobcache.load([a, b])
    assert jobcache.load([a]).v[0] == 0.1 + 0.2
    with pytest.raises(ZeroDivisionError):
        jobcache.run_cached(b, lambda: [1 / 0])
    assert not b.exists()

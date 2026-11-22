"""Scenario plumbing: uncalibrated scenarios refuse to run; the measured sensor-model path
(with a SYNTHETIC model file written to tmp — never to configs/) is deterministic and
behaves as specified; the curve fitter recovers known parameters."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from swarmsar.env.fast_env import FastEnv
from swarmsar.env.scenarios import Curve, ScenarioNotCalibrated, load_specs

HARD = {"n_victims": 5, "acoustic_radius": 25.0, "victim_radius": [10.0, 135.0]}
REPO = Path(__file__).resolve().parent.parent


def _curve(p_max, d50, scale, k=0.0):
    return {"p_max": p_max, "d50": d50, "scale": scale, "occlusion_k": k, "d_measured": [0, 60]}


def _model(cam=(0.95, 12.0, 2.0), th=(0.9, 20.0, 3.0), fa=(0.5, 20.0, 3.0), audio=(0.9, 25.0, 3.0)):
    return {"camera": _curve(*cam), "thermal": _curve(*th), "thermal_false_alarm": _curve(*fa),
            "audio": _curve(*audio), "doa_sigma_deg": {"distance_m": [0, 50], "sigma_deg": [3, 8]},
            "sources": {"synthetic": "unit test"}}


@pytest.fixture
def models(tmp_path):
    def write(**scn):
        p = tmp_path / "models.yaml"
        p.write_text(yaml.safe_dump({"scenarios": scn}), encoding="utf-8")
        return str(p)
    return write


def test_uncalibrated_scenario_raises(tmp_path):
    with pytest.raises(ScenarioNotCalibrated):
        FastEnv({"scenario": "forest", "sensor_models_file": str(tmp_path / "missing.yaml")})
    with pytest.raises(ScenarioNotCalibrated):
        FastEnv({"scenario": "clear", "sensor_model": "measured", "sensor_models_file": str(tmp_path / "m.yaml")})


def test_unknown_scenario_and_bad_sensor_model(models):
    with pytest.raises(ValueError):
        FastEnv({"scenario": "volcano", "sensor_models_file": models(forest=_model())})
    with pytest.raises(ValueError):
        FastEnv({"scenario": "forest", "sensor_model": "legacy"})
    with pytest.raises(ValueError):
        FastEnv({"sensor_model": "guess"})


def test_hot_spot_scenario_needs_false_alarm_curve(models):
    m = _model()
    del m["thermal_false_alarm"]
    with pytest.raises(ScenarioNotCalibrated):
        FastEnv({"scenario": "fire", "sensor_models_file": models(fire=m)})


def _run(cfg, seed=3, steps=1500):
    env = FastEnv(cfg)
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        _, _, d, _ = env.step(rng.uniform(-1, 1, (env.n, 3)))
        if d["__all__"]:
            break
    return env


def test_measured_path_deterministic_and_world_follows_spec(models):
    cfg = {**HARD, "scenario": "fire", "sensor_models_file": models(fire=_model())}
    a, b = _run(cfg), _run(cfg)
    assert a.episode_metrics() == b.episode_metrics() or all(
        (a.episode_metrics()[k] == b.episode_metrics()[k]) or a.episode_metrics()[k] != a.episode_metrics()[k]
        for k in a.episode_metrics())
    spec = load_specs()["fire"]
    lo, hi = spec["victim_occlusion"]
    assert len(a.hot_spots) == spec["hot_spots"]
    assert ((a.occlusion >= lo) & (a.occlusion <= hi)).all()
    for hx, hy in a.hot_spots:
        assert math.hypot(hx, hy) <= a.PATROL_RADIUS
        assert min(math.hypot(hx - vx, hy - vy) for vx, vy in a.victims) >= 10.0
    m = a.episode_metrics()
    assert m["scenario"] == "fire" and "false_alarm_diversions" in m and "false_alarm_time_s" in m


def test_hot_spots_cause_diversions_and_cost_time(models):
    cfg = {**HARD, "scenario": "fire", "sensor_models_file": models(fire=_model(fa=(0.9, 30.0, 3.0)))}
    env = _run(cfg, seed=5)
    m = env.episode_metrics()
    assert m["false_alarm_diversions"] > 0 and m["false_alarm_time_s"] > 0
    assert env.rejected[:, len(env.victims):].any()      # hot spots get rejected, not confirmed


def test_blind_camera_and_thermal_rescue_nobody(models):
    cfg = {**HARD, "scenario": "night", "end_on_all_rescued": False, "max_steps": 600,
           "sensor_models_file": models(night=_model(cam=(0.0, 5.0, 1.0), th=(0.0, 5.0, 1.0), fa=(0.0, 5.0, 1.0)))}
    env = _run(cfg, steps=600)
    assert env.episode_metrics()["victims_rescued"] == 0


def test_better_sensors_rescue_faster(models):
    good = models(smoke=_model())
    t_good = np.mean([_run({**HARD, "scenario": "smoke", "sensor_models_file": good}, seed=s).sim_time
                      for s in range(4)])
    bad = models(smoke=_model(cam=(0.3, 4.0, 1.0), th=(0.3, 4.0, 1.0), audio=(0.5, 10.0, 2.0)))
    t_bad = np.mean([_run({**HARD, "scenario": "smoke", "sensor_models_file": bad}, seed=s).sim_time
                     for s in range(4)])
    assert t_good < t_bad


def test_curve_math():
    c = Curve(p_max=0.8, d50=20.0, scale=4.0, occlusion_k=2.0)
    assert c.p(20.0) == pytest.approx(0.4)
    assert c.p(20.0, occlusion=0.5) == pytest.approx(0.1)
    assert c.p(c.max_range()) == pytest.approx(1e-3, rel=1e-3)


def test_fitter_recovers_parameters():
    spec = importlib.util.spec_from_file_location("fit", REPO / "scripts" / "fit_scenario_models.py")
    fit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fit)
    rng = np.random.default_rng(0)
    true = Curve(p_max=0.9, d50=25.0, scale=4.0, occlusion_k=1.5)
    d = rng.uniform(2, 60, 4000)
    o = rng.uniform(0, 0.8, 4000)
    succ = rng.random(4000) < np.array([true.p(x, y) for x, y in zip(d, o, strict=True)])
    r = fit.fit_curve(d, succ.astype(float), np.ones(4000), o)
    assert r["p_max"] == pytest.approx(0.9, abs=0.05)
    assert r["d50"] == pytest.approx(25.0, abs=1.5)
    assert r["scale"] == pytest.approx(4.0, abs=1.0)
    assert r["occlusion_k"] == pytest.approx(1.5, abs=0.4)
    with pytest.raises(ValueError):
        fit.fit_curve([10, 10], [1, 0], [1, 1])


def test_eval_scenarios_config_matches_spec():
    cfg = yaml.safe_load((REPO / "configs" / "eval_scenarios.yaml").read_text(encoding="utf-8"))
    assert cfg["scenarios"] == ["clear", "forest", "night"]   # smoke, fire dropped (configs/SCENARIOS.md)
    assert set(cfg["scenarios"]) <= set(load_specs())
    assert cfg["n_drones"] == [5] and cfg["episodes"] == 30 and cfg["env"]["sensor_model"] == "measured"

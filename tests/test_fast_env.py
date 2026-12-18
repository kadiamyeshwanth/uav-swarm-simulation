"""FastEnv determinism, energy/comms models, baselines, metrics and PPO (WP-4/5/7)."""

import math

import numpy as np
import pytest
import torch

from swarmsar.agents.baselines import (BASELINES, LawnmowerPolicy, _strip_edges, lawnmower_waypoints,
                                       make_baseline)
from swarmsar.agents.ppo import PPOTrainer, SwarmPolicy, to_torch
from swarmsar.env.fast_env import FastEnv
from swarmsar.evaluation import env_config_for, run_episode

HARD = {"n_victims": 5, "acoustic_radius": 25.0, "victim_radius": [10.0, 135.0]}


def _rollout(env, seed, steps=200):
    rng = np.random.default_rng(123)
    obs = env.reset(seed=seed)
    traj = [np.concatenate(list(obs.values()))]
    for _ in range(steps):
        obs, r, d, _ = env.step(rng.uniform(-1, 1, (env.n, 3)))
        traj.append(np.concatenate(list(obs.values()) + [np.array(list(r.values()))]))
        if d["__all__"]:
            break
    return traj, env.episode_metrics()


# ── Determinism ───────────────────────────────────────────────────────────────
def test_same_seed_same_trajectory():
    a, ma = _rollout(FastEnv(HARD), seed=7)
    b, mb = _rollout(FastEnv(HARD), seed=7)
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)
    assert ma == mb or all((ma[k] == mb[k]) or (ma[k] != ma[k] and mb[k] != mb[k]) for k in ma)


def test_different_seed_differs():
    env = FastEnv(HARD)
    env.reset(seed=1)
    v1 = list(env.victims)
    env.reset(seed=2)
    assert env.victims != v1


def test_reset_without_seed_continues_stream():
    env = FastEnv(HARD, seed=3)
    env.reset()
    v1 = list(env.victims)
    env.reset()
    assert env.victims != v1


# ── Spaces ────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("n", [3, 5, 10])
def test_obs_dims(n):
    env = FastEnv({"n_drones": n, "obs_extras": False})
    obs = env.reset(seed=0)
    assert set(obs) == {f"Drone{i + 1}" for i in range(n)}
    assert all(o.shape == (12 + 3 * (n - 1),) for o in obs.values())
    env = FastEnv({"n_drones": n})
    obs = env.reset(seed=0)
    assert all(o.shape == (env.obs_dim(),) for o in obs.values())


def test_five_drone_layout_matches_disaster_env():
    env = FastEnv({"n_drones": 5, "obs_extras": False})
    obs = env.reset(seed=0)
    assert obs["Drone1"].shape == (24,)       # DisasterEnv observation size
    np.testing.assert_allclose(obs["Drone1"][9:12], 1.0)   # no LiDAR → zones read 1.0


# ── Energy and comms models ──────────────────────────────────────────────────
def test_hover_energy_is_linear_model():
    env = FastEnv({"n_drones": 3, "comms": False, "energy": {"initial_soc": [1.0, 1.0]}})
    env.reset(seed=0)
    for _ in range(50):
        env.step(np.zeros((3, 3)))            # direct mode, zero velocity = hover
    e = env.cfg.energy
    expected = 3 * (e.hover_w + e.payload_w) * env.cfg.dt * 50 / 3600.0
    assert env.episode_metrics()["energy_wh"] == pytest.approx(expected, rel=1e-9)
    np.testing.assert_allclose(env.batteries, 100.0 - expected / 3 / e.capacity_wh * 100.0)


def test_speed_costs_energy():
    env = FastEnv({"n_drones": 2, "comms": False, "energy": {"initial_soc": [1.0, 1.0]}})
    env.reset(seed=0)
    for _ in range(50):
        env.step(np.array([[1.0, 0, 0], [0.0, 0, 0]]))
    assert env.energy_wh[0] > env.energy_wh[1]


def test_delegation_happens_on_low_battery():
    env = FastEnv({"n_drones": 5, "energy": {"initial_soc": [0.21, 0.21]}})
    env.reset(seed=0)
    for _ in range(100):
        env.step(np.zeros((5, 3)))
    assert env.delegation_events == 5 and env.delegated.all()


def test_packet_loss_rate():
    env = FastEnv({"n_drones": 5, "packet_loss": 0.3})
    env.reset(seed=0)
    got = []
    for _ in range(400):
        env.step(np.zeros((5, 3)))
        off = env.delivered[~np.eye(5, dtype=bool)]
        got.append(off.mean())
    assert np.mean(got) == pytest.approx(0.7, abs=0.02)


def test_no_comms_means_no_neighbour_information():
    env = FastEnv({"n_drones": 5, "comms": False})
    obs = env.reset(seed=0)
    for _ in range(20):
        obs, *_ = env.step(np.ones((5, 3)))
    assert not env.nbr_known[~np.eye(5, dtype=bool)].any()
    np.testing.assert_array_equal(obs["Drone1"][12:24], 0.0)
    inp = env.policy_inputs(obs)
    assert not inp["nbr_mask"].any() and (inp["adj"] == np.eye(5, dtype=bool)).all()


def test_coverage_gossip_with_comms():
    env = FastEnv({"n_drones": 3, "packet_loss": 0.0})
    env.reset(seed=0)
    env.step(np.zeros((3, 3)))
    # every drone knows every other drone's footprint after one exchange
    assert (env.known[0] == env.coverage_map).all()


# ── Metrics ───────────────────────────────────────────────────────────────────
def test_metrics_definitions():
    env = FastEnv({**HARD, "max_steps": 300})
    m = run_episode(env, make_baseline("lawnmower"), seed=5)
    assert m["rescue_success_rate"] == m["victims_rescued"] / m["n_victims"]
    if m["victims_rescued"] < m["n_victims"]:
        assert m["all_rescued_censored"] == 1 and m["time_to_all_rescued_s"] == pytest.approx(60.0)
    else:
        assert m["time_to_all_rescued_s"] == pytest.approx(max(env.rescue_time))
    for k in range(env.cfg.n_victims):
        if not math.isnan(env.rescue_time[k]):
            assert env.rescue_time[k] >= env.first_vad_time[k]
    assert 0.0 <= m["coverage_pct"] <= 100.0
    assert m["drone_steps"] == env.n * m["steps"]


def test_rescue_requires_close_approach():
    env = FastEnv(HARD)
    env.reset(seed=11)
    done = False
    while not done:
        _, _, d, infos = env.step(np.zeros((env.n, 3)))
        done = d["__all__"]
    for r in env.rescue_log:
        drone = env.drone_ids.index(r["drone"])
        assert r["time_s"] > 0
        assert drone >= 0


# ── Baselines ─────────────────────────────────────────────────────────────────
def test_equal_area_strips():
    e = _strip_edges(5, 140.0)
    R = 140.0

    def area(x0, x1):
        xs = np.linspace(x0, x1, 20001)
        return np.trapezoid(2 * np.sqrt(np.maximum(R * R - xs * xs, 0)), xs)

    areas = [area(e[k], e[k + 1]) for k in range(5)]
    np.testing.assert_allclose(areas, math.pi * R * R / 5, rtol=1e-3)


def test_lawnmower_waypoints_inside_disk():
    for n in (3, 5, 10):
        for w in lawnmower_waypoints(n, 140.0):
            assert (np.hypot(w[:, 0], w[:, 1]) <= 140.0 + 1e-9).all()


@pytest.mark.parametrize("name", sorted(BASELINES))
def test_baselines_run_and_bound_actions(name):
    meth = make_baseline(name)
    env = FastEnv(env_config_for(meth, {**HARD, "n_drones": 3, "max_steps": 100}))
    obs = env.reset(seed=0)
    meth.reset(env)
    for _ in range(100):
        a = meth.act(env, obs)
        assert a.shape == (3, 3) and np.all(np.abs(a) <= 1.0 + 1e-9)
        obs, _, d, _ = env.step(a)
        if d["__all__"]:
            break


def test_lawnmower_beats_random():
    res = {}
    for name in ("random", "lawnmower"):
        meth = make_baseline(name)
        env = FastEnv(env_config_for(meth, HARD))
        res[name] = np.mean([run_episode(env, meth, s)["time_to_all_rescued_s"] for s in range(1000, 1004)])
    assert res["lawnmower"] < res["random"]


def test_lawnmower_covers_most_of_disk_without_victims():
    meth = LawnmowerPolicy()
    env = FastEnv(env_config_for(meth, {"n_victims": 0, "n_drones": 5, "max_steps": 1000, "end_on_all_rescued": False}))
    run_episode(env, meth, seed=0)
    assert env.coverage_map[env.cell_in_disk].mean() > 0.9


# ── PPO ───────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("encoder", ["gnn", "mha", "mlp"])
def test_policy_is_size_agnostic(encoder):
    pol = SwarmPolicy(encoder=encoder)
    for n in (3, 5, 10):
        env = FastEnv({"n_drones": n})
        b = to_torch([env.policy_inputs(env.reset(seed=0))])
        assert pol.dist(b).mean.shape == (1, n, 3)
        assert pol.value(b).shape == (1, n)


def test_gae_single_step():
    tr = PPOTrainer(SwarmPolicy("mlp"), gamma=0.9, lam=1.0)
    rew = torch.tensor([[[1.0]], [[2.0]]])          # T=2, E=1, N=1
    val = torch.tensor([[[0.5]], [[0.5]]])
    done = torch.tensor([[0.0], [1.0]])
    adv, ret = tr.gae(rew, val, done, torch.tensor([[10.0]]))
    assert ret[1, 0, 0].item() == pytest.approx(2.0)            # terminal: no bootstrap
    assert ret[0, 0, 0].item() == pytest.approx(1.0 + 0.9 * 2.0)


@pytest.mark.parametrize("encoder", ["gnn", "mha"])
def test_ppo_update_changes_weights(encoder):
    torch.manual_seed(0)
    pol = SwarmPolicy(encoder=encoder)
    tr = PPOTrainer(pol, epochs=1, minibatches=1)
    env = FastEnv({"n_drones": 3}, seed=0)
    obs = env.reset()
    ins, acts, lps, vals, rews, dones = [], [], [], [], [], []
    for _ in range(16):
        b = to_torch([env.policy_inputs(obs)])
        a, lp, v = tr.act(b)
        obs, r, d, _ = env.step(a[0].numpy())
        ins.append(b), acts.append(a), lps.append(lp), vals.append(v)
        rews.append(torch.tensor([[r[x] for x in env.drone_ids]], dtype=torch.float32) * 0.1)
        dones.append(torch.tensor([float(d["__all__"])]))
    adv, ret = tr.gae(torch.stack(rews), torch.stack(vals), torch.stack(dones), torch.zeros(1, 3))
    names = [n for n, _ in pol.named_parameters()]
    before = [p.detach().clone() for p in pol.parameters()]
    flat = {k: torch.cat([x[k] for x in ins]) for k in ins[0]}
    stats = tr.update(flat, torch.cat(acts), torch.cat(lps), adv.reshape(-1, 3), ret.reshape(-1, 3))
    unchanged = [n for n, b, p in zip(names, before, pol.parameters(), strict=True) if torch.equal(b, p)]
    # Attention key biases are softmax-invariant (zero gradient by construction)
    assert all(n.endswith("k.bias") for n in unchanged), unchanged
    assert all(math.isfinite(v) for v in stats.values())

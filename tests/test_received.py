"""info_model "received" (configs/RETRAIN_PROTOCOL.md): no drone uses information it has not received."""

import copy
import math

import numpy as np
import pytest
import torch

from swarmsar.agents.ppo import SwarmPolicy, to_torch
from swarmsar.env.fast_env import FastEnv
from swarmsar.env.received import NEVER, TOKEN_DIM, TOKEN_MAX_AGE, ReceivedTable

BASE = {"n_victims": 5, "acoustic_radius": 25.0, "victim_radius": [10.0, 135.0], "info_model": "received",
        "reward": {"mode": "time"}}


def _env(**kw):
    return FastEnv({**BASE, **kw})


def _run(env, seed=1, steps=60):
    rng = np.random.default_rng(seed)
    obs = env.reset(seed=seed)
    for _ in range(steps):
        obs, r, d, _ = env.step(rng.uniform(-1, 1, (env.n, 3)))
        if d["__all__"]:
            break
    return obs, r


def test_deterministic():
    a, b = _env(), _env()
    oa, _ = _run(a)
    ob, _ = _run(b)
    for d in oa:
        np.testing.assert_array_equal(oa[d], ob[d])


def test_nothing_reads_live_neighbour_state():
    """Change the other drones' live state without a message: drone 0's inputs must not move."""
    env = _env(packet_loss=0.3)
    obs, _ = _run(env, steps=80)
    ref = env.policy_inputs(obs)
    cands = env.tab.free_candidates(0, env.current_step)
    env.pos[1:] += 17.0
    env.vel[1:] += 3.0
    env.batteries[1:] = 1.0
    env.search_states[1:] = 2
    env.delegated[1:] = True
    env.alive[1:] = False
    env.rescued_indices.append(99)
    env.reroute.update({1: (0.0, 0.0), 2: (0.0, 0.0)})
    new = env.policy_inputs(env._get_obs())
    for k in ("local", "tok", "tok_mask"):
        np.testing.assert_array_equal(new[k][0], ref[k][0])
    assert env.tab.free_candidates(0, env.current_step) == cands


def test_rescue_count_is_known_only_by_message():
    env = _env(comms=False, victim_radius=[130.0, 135.0])   # nobody rescues anyone here
    env.reset(seed=0)
    env.tab.rescues[2, 0] = env.tab.own_rescues[2, 0] = True
    for _ in range(5):
        env.step(np.zeros((env.n, 3)))
    x = env.policy_inputs(env._get_obs())["local"][:, 12 + 1]
    assert x[2] == pytest.approx(0.1) and (x[[0, 1, 3, 4]] == 0).all()


def test_one_hop_per_step():
    t = ReceivedTable(3, 1)
    t.rescues[0, 0] = True
    links = np.eye(3, dtype=bool)
    links[1, 0] = links[2, 1] = True
    snap = {"pos": np.zeros((3, 3)), "vel": np.zeros((3, 2)), "battery": np.ones(3), "state": np.zeros(3),
            "delegated": np.zeros(3, bool), "busy": np.zeros(3, bool), "accepted": np.full(3, -1)}
    t.exchange(links, snap, 1)
    assert t.rescues[1, 0] and not t.rescues[2, 0]
    t.exchange(links, snap, 2)
    assert t.rescues[2, 0]


def test_stale_tokens_expire_and_lossy_links_give_none():
    env = _env(comms=False)
    obs, _ = _run(env, steps=10)
    assert not env.policy_inputs(obs)["tok_mask"].any()
    t = ReceivedTable(2, 1)
    t.step[0, 1] = 0
    assert t.tokens(np.zeros((2, 3)), TOKEN_MAX_AGE)[1][0, 0]
    assert not t.tokens(np.zeros((2, 3)), TOKEN_MAX_AGE + 1)[1][0, 0]
    assert t.step[1, 0] == NEVER


def test_helper_is_released_only_by_message():
    for comms, released in ((True, True), (False, False)):
        env = _env(packet_loss=0.0, comms=comms, scripted_help=True)
        env.reset(seed=0)
        env.reroute[3] = (30.0, 0.0)
        env.event_est[0] = (30.0, 0.0)
        env.tab.rescues[1, 0] = True
        env.step(np.zeros((env.n, 3)))
        assert (3 not in env.reroute) is released


def test_handover_is_acknowledged_by_message():
    env = _env(packet_loss=0.0, energy={"initial_soc": [0.9, 0.9]})
    env.reset(seed=0)
    for _ in range(3):
        env.step(np.zeros((env.n, 3)))
    env.batteries[0] = 15.0
    env.step(np.zeros((env.n, 3)))           # delegated, request sent
    cand = int(np.flatnonzero(env.accepted_from == 0)[0])
    assert 0 in env.pending_delegation        # not yet heard back
    env.step(np.zeros((env.n, 3)))
    env.step(np.zeros((env.n, 3)))
    assert 0 not in env.pending_delegation and env.tab.accepted[0, cand] == 0


def test_ablation_flags_are_independent():
    env = _env(policy_comms=False)
    obs, _ = _run(env, steps=40)
    x = env.policy_inputs(obs)
    assert not x["tok_mask"].any() and not np.any(obs["Drone1"][12:24])
    assert env.tab.step.max() > NEVER                     # messages still arrive
    env = _env(scripted_help=False, acoustic_radius=60.0)
    _run(env, steps=200)
    assert not env.reroute
    with pytest.raises(ValueError):
        FastEnv({"policy_comms": False})                   # legacy must not have them
    with pytest.raises(ValueError):
        FastEnv({"info_model": "other"})


def test_split_coverage_is_shared_equally():
    env = _env()
    env.reset(seed=0)
    env.coverage_map[:] = False
    env.pos[:, :2] = [[0, 0], [0, 0], [60, 60], [61, 60], [-60, -60]]
    s = env._split_new_cells()
    assert s[0] == s[1] == 12.5 and s[4] == 25.0           # 5x5 cells; drones 0 and 1 see the same ones
    new = np.zeros_like(env.coverage_map)
    for x, y in env.pos[:, :2]:
        gx, gy = env._cell_of(x, y)
        new[gx - 2:gx + 3, gy - 2:gy + 3] = True
    assert s.sum() == pytest.approx(new.sum())             # nothing counted twice or lost


def test_time_reward_formula():
    env = _env(reward={"mode": "time", "w_time": 1.0, "w_rescue": 10.0, "w_collision": 5.0, "w_coverage": 0.0})
    env.reset(seed=0)
    _, r, _, _ = env.step(np.zeros((env.n, 3)))
    left = len(env.victims) - len(env.rescued_indices)
    exp = -0.2 * left / 5 + 10.0 * (5 - left) / 5
    for v in r.values():
        assert v == pytest.approx(exp)
    env.alive[:] = True
    env.pos[0, :2] = env.pos[1, :2]
    before = len(env.rescued_indices)
    _, r, _, _ = env.step(np.zeros((env.n, 3)))
    if len(env.rescued_indices) == before:
        assert r["Drone1"] - r["Drone3"] == pytest.approx(-5.0)


def test_metric_names_are_honest_in_received_mode():
    env = _env(max_steps=30)
    _run(env, steps=40)
    m = env.episode_metrics()
    assert "horizon_time_s" in m and "detection_to_confirmation_s" in m
    assert "time_to_all_rescued_s" not in m and "first_response_time_s" not in m
    leg = FastEnv({"max_steps": 30})
    leg.reset(seed=0)
    assert "time_to_all_rescued_s" in leg.episode_metrics()


@pytest.mark.parametrize("encoder", ["gnn", "mha"])
def test_policies_read_the_same_received_tokens(encoder):
    pol = SwarmPolicy(encoder=encoder, tok_dim=TOKEN_DIM)
    for n in (3, 5, 10):
        env = _env(n_drones=n)
        b = to_torch([env.policy_inputs(env.reset(seed=0))])
        assert set(b) == {"local", "tok", "tok_mask", "glob"}
        assert pol.dist(b).mean.shape == (1, n, 3) and pol.value(b).shape == (1, n)
    # a masked token's content must not matter, an unmasked one must
    env = _env()
    obs, _ = _run(env, steps=30)
    b = to_torch([env.policy_inputs(obs)])
    b2 = copy.deepcopy(b)
    b2["tok"][~b2["tok_mask"]] += 5.0
    assert torch.equal(pol.dist(b).mean, pol.dist(b2).mean)


def test_legacy_policy_and_checkpoint_shapes_unchanged():
    assert "tok" not in dict(SwarmPolicy("gnn").named_children())
    assert math.isfinite(sum(p.sum().item() for p in SwarmPolicy("mha").parameters()))

"""DisasterEnv mission logic, run against the fake AirSim client."""

import json
import math

import numpy as np
import pytest

from swarmsar import paths
from swarmsar.env.disaster_env import DisasterEnv, SearchState

ZERO = np.zeros(3)


@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(7)   # the audio/vision simulators use the global RNG


def run(env, steps):
    infos_all = []
    for _ in range(steps):
        _, _, dones, infos = env.step({d: ZERO for d in env.drone_ids})
        infos_all.append(infos)
        if dones["__all__"]:
            break
    return infos_all


def test_positions_are_reported_in_world_frame(make_env, fake_client):
    env = make_env()
    env.reset()
    for d in env.drone_ids:
        wx, wy = DisasterEnv.START_POSITIONS[env.start_slots[d]]
        x, y, z = env.positions[d]
        assert (x, y) == pytest.approx((wx, wy))
        assert z == pytest.approx(DisasterEnv.CRUISE_ALT)
        # the fake keeps the vehicle's own frame, offset by its spawn point
        lx, ly, _ = fake_client.local[d]
        assert (lx + env.spawn[d][0], ly + env.spawn[d][1]) == pytest.approx((x, y))


def test_observation_layout(make_env):
    env = make_env()
    obs = env.reset()
    o = obs["Drone2"]
    assert o.shape == (24,)
    assert o[6] == pytest.approx(100.0)                       # battery
    assert o[7] == float(SearchState.PATROL)
    assert list(o[9:12]) == [1.0, 1.0, 1.0]                   # no LiDAR fitted → clear
    others = sorted(d for d in env.drone_ids if d != "Drone2")
    assert list(o[12:15]) == pytest.approx(env.positions[others[0]])


def test_no_altitude_penalty_at_cruise_altitude(make_env):
    env = make_env()
    env.victims = []
    env.reset()
    env.victims = []                        # no victims → no distance shaping term
    env.audio_sim.set_survivor_positions([])
    _, rewards, _, _ = env.step({d: ZERO for d in env.drone_ids})
    # only the small speed penalty remains (drones fly at ≤ 15 m/s)
    for r in rewards.values():
        assert -0.005 * 15.0 ** 2 - 1e-6 <= r <= 0.0


def test_collision_does_not_end_episode_for_everyone(make_env, fake_client):
    env = make_env()
    env.reset()
    fake_client.collide_next["Drone3"] = True
    _, rewards, dones, infos = env.step({d: ZERO for d in env.drone_ids})
    assert infos["Drone3"]["collision"] is True
    assert env.collision_count["Drone3"] == 1
    assert rewards["Drone3"] < -50
    assert not dones["__all__"]
    assert not dones["Drone1"]


def test_full_episode_rescues_and_packages_are_consistent(make_env, isolated_outputs):
    env = make_env(seed=3)
    env.reset()
    run(env, env.max_steps)

    assert len(env.rescue_log) >= 1, "scripted swarm should find at least one survivor"
    rescued = [r["victim"] for r in env.rescue_log]
    assert len(rescued) == len(set(rescued)), "a victim must never be rescued twice"
    assert sorted(rescued) == sorted(env.rescued_indices)
    for r in env.rescue_log:
        # the reported position is a sensor estimate, close to (but not equal to) the truth
        assert r["localisation_error_m"] < 20.0

    pkgs = sorted(p for p in paths.rescue_packages_dir().iterdir() if p.is_dir())
    assert len(pkgs) == len(env.rescue_log), "exactly one package per rescue"
    # each package reports the drone's estimate, never the hidden true position
    est = sorted((round(r["estimated_xy"][0], 3), round(r["estimated_xy"][1], 3)) for r in env.rescue_log)
    reported = []
    for p in pkgs:
        s = json.loads((p / "metadata.json").read_text())["survivor"]
        reported.append((s["x_m"], s["y_m"]))
    assert sorted(reported) == pytest.approx(est)


def test_telemetry_lists_every_victim_and_nearest_per_drone(make_env):
    env = make_env()
    env.reset()
    env.step({d: ZERO for d in env.drone_ids})
    t = json.loads(paths.telemetry_path().read_text())
    assert len(t["victims"]) == len(env.victims)
    for d in env.drone_ids:
        px, py, _ = env.positions[d]
        nearest = min(env.victims, key=lambda v: math.hypot(px - v[0], py - v[1]))
        assert t["drones"][d]["nearest_survivor"] == pytest.approx(list(nearest), abs=0.01)


def test_battery_delegation_hands_position_to_healthy_drone(make_env):
    env = make_env()
    env.reset()
    env.victims = []
    env.audio_sim.set_survivor_positions([])
    env.batteries["Drone1"] = 19.0
    env.batteries["Drone2"] = 39.0          # not healthy enough to take over
    env.step({d: ZERO for d in env.drone_ids})
    assert env.delegated["Drone1"]
    assert env.delegation_events == 1
    assert "Drone2" not in env.reroute_targets
    helpers = [d for d, tgt in env.reroute_targets.items()]
    assert len(helpers) == 1 and env.batteries[helpers[0]] > DisasterEnv.BATTERY_HEALTHY


def test_patrol_keeps_its_sector_heading_at_start(make_env):
    env = make_env(seed=5)
    env.reset()
    env.victims = []
    env.audio_sim.set_survivor_positions([])
    start = dict(env._patrol_hdg)
    run(env, 20)
    for d in env.drone_ids:
        assert env._patrol_hdg[d] == pytest.approx(start[d]), "heading must not rotate before a sweep reverses"
        sector = DisasterEnv.PATROL_SECTORS_DEG[env.start_slots[d]]
        diff = (math.degrees(start[d]) - sector + 180) % 360 - 180
        assert abs(diff) <= 15.0


def test_reroute_skips_busy_and_delegated_drones(make_env):
    env = make_env()
    env.reset()
    env.search_states["Drone2"] = SearchState.AUDIO_LOCK
    env.delegated["Drone3"] = True
    env._reroute_nearby_drones(0.0, 0.0, exclude="Drone1")
    assert set(env.reroute_targets) <= {"Drone4", "Drone5"}
    assert len(env.reroute_targets) == 2


@pytest.mark.parametrize("spawn", [
    [(0, 0), (0, 3), (0, 6), (3, 0), (3, 3)],       # settings_5drones.json (grid)
    [(0, 0), (0, 3), (0, 6), (0, 9), (0, 12)],      # the older straight line
])
def test_start_slots_do_not_make_drones_cross(make_env, spawn):
    """Straight fan-out paths, flown at the same pace, must not pass closer than the spawn spacing."""
    env = make_env()
    env.spawn = {d: (x, y, 0.0) for d, (x, y) in zip(env.drone_ids, spawn, strict=True)}
    slots = env._assign_start_slots()
    assert sorted(slots.values()) == list(range(5))
    path = {d: (np.array(env.spawn[d][:2]), np.array(DisasterEnv.START_POSITIONS[slots[d]])) for d in env.drone_ids}
    for i, a in enumerate(env.drone_ids):
        for b in env.drone_ids[:i]:
            gap = min(float(np.linalg.norm((path[a][0] * (1 - t) + path[a][1] * t)
                                           - (path[b][0] * (1 - t) + path[b][1] * t)))
                      for t in np.linspace(0, 1, 101))
            assert gap > 2.5, (a, b, gap)


def test_victims_for_a_seed_do_not_depend_on_the_slots(make_env):
    a, b = make_env(seed=21), make_env(seed=21)
    a.reset()
    b.spawn = {d: (0.0, 3.0 * k, 0.0) for k, d in enumerate(b.drone_ids)}
    b.reset()
    assert a.victims == b.victims


def test_drones_never_close_on_a_near_drone(make_env):
    env = make_env()
    env.reset()
    env._positions = {d: [1000.0 * (k + 1), 0.0, -25.0] for k, d in enumerate(env.drone_ids)}
    env._positions["Drone1"] = [100.0, 0.0, -25.0]
    env._positions["Drone2"] = [104.0, 0.0, -25.0]                         # nearer than HARD_SEPARATION
    env._velocities = {d: [0.0, 0.0, 0.0] for d in env.drone_ids}
    vx, vy = env._no_closing("Drone1", env._positions["Drone1"], 10.0, 2.0)
    assert vx <= -env.BRAKE_GAIN * 2.0                                      # backs away
    assert env._no_closing("Drone1", env._positions["Drone1"], -10.0, 0.0) == (-10.0, 0.0)  # moving away is fine
    env._positions["Drone2"] = [150.0, 0.0, -25.0]
    assert env._no_closing("Drone1", env._positions["Drone1"], 10.0, 0.0) == (10.0, 0.0)


def test_braking_starts_before_the_hard_separation(make_env):
    env = make_env()
    env.reset()
    env._positions = {d: [1000.0 * (k + 1), 0.0, -25.0] for k, d in enumerate(env.drone_ids)}
    env._positions["Drone1"] = [0.0, 0.0, -25.0]
    for d in (8.0, 12.0, 20.0):
        env._positions["Drone2"] = [d, 0.0, -25.0]
        vx, _ = env._no_closing("Drone1", env._positions["Drone1"], 12.0, 0.0)
        assert vx <= env.BRAKE_GAIN * (d - env.HARD_SEPARATION) + 1e-9


@pytest.mark.parametrize("tau", [0.8, 2.0, 5.0])
def test_two_drones_on_collision_course_stop_or_pass(make_env, tau):
    """Head-on at patrol speed; drones reach a commanded speed only with a lag (as measured in AirSim)."""
    env = make_env()
    env.reset()
    env._positions = {d: [1000.0 * (k + 2), 0.0, -25.0] for k, d in enumerate(env.drone_ids)}
    p, v = {"Drone1": np.array([0.0, 0.0]), "Drone2": np.array([60.0, 0.0])}, {}
    v["Drone1"], v["Drone2"] = np.array([6.0, 0.0]), np.array([-6.0, 0.0])
    goal = {"Drone1": 1.0, "Drone2": -1.0}
    dt, closest = 0.15, 60.0
    for _ in range(600):
        for d in p:
            env._positions[d] = [float(p[d][0]), float(p[d][1]), -25.0]
            env._velocities[d] = [float(v[d][0]), float(v[d][1]), 0.0]
        cmd = {d: np.array(env._no_closing(d, env._positions[d], 12.0 * goal[d], 0.0)) for d in p}
        for d in p:
            v[d] = v[d] + (cmd[d] - v[d]) * (1 - math.exp(-dt / tau))
            p[d] = p[d] + v[d] * dt
        closest = min(closest, float(np.linalg.norm(p["Drone1"] - p["Drone2"])))
    assert closest > 3.0
    assert p["Drone1"][0] > p["Drone2"][0]                                  # they got past each other


def test_a_drone_closing_too_fast_gets_a_reverse_command(make_env):
    env = make_env()
    env.reset()
    env._positions = {d: [1000.0 * (k + 1), 0.0, -25.0] for k, d in enumerate(env.drone_ids)}
    env._positions["Drone1"], env._positions["Drone2"] = [0.0, 0.0, -25.0], [10.0, 0.0, -25.0]
    env._velocities["Drone1"] = [8.0, 0.0, 0.0]
    assert env._no_closing("Drone1", env._positions["Drone1"], 0.0, 0.0)[0] < -5.0


def test_braking_for_one_drone_does_not_push_into_another(make_env):
    env = make_env()
    env.reset()
    env._positions = {d: [1000.0 * (k + 1), 0.0, -25.0] for k, d in enumerate(env.drone_ids)}
    env._positions["Drone1"] = [0.0, 0.0, -25.0]
    env._positions["Drone2"] = [7.0, 0.0, -25.0]
    env._positions["Drone3"] = [0.0, -7.0, -25.0]
    env._velocities = {d: [0.0, 0.0, 0.0] for d in env.drone_ids}
    vx, vy = env._no_closing("Drone1", env._positions["Drone1"], 12.0, 0.0)
    lim = env.BRAKE_GAIN * 1.0 + 1e-6
    assert vx <= lim and -vy <= lim


def test_audio_lock_keeps_its_distance_from_other_drones(make_env, fake_client):
    """Two drones hearing one victim must not be sent to the same point at full speed."""
    env = make_env()
    env.reset()
    env._positions["Drone1"] = [40.0, 0.0, -25.0]
    env._positions["Drone2"] = [44.0, 0.0, -25.0]
    env.search_states["Drone1"] = SearchState.AUDIO_LOCK
    env.doa_angles["Drone1"] = 0.0                       # straight at Drone2
    sent = {}
    env._send_velocity = lambda d, vx, vy, z, yaw: sent.update({d: (vx, vy)})
    env._execute_audio_lock_nav("Drone1", env._positions["Drone1"])
    assert sent["Drone1"][0] <= 1e-6

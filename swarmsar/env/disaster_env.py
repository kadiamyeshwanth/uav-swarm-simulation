"""
disaster_env.py — Multi-agent UAV swarm disaster-rescue environment (AirSim)
=============================================================================

Five drones search a LandscapeMountains map for survivors, using:

  * a scripted star-sweep patrol (the policy action adds a bounded correction),
  * the simulated audio pipeline (GHDSS → MUSIC → VAD) to lock onto a survivor,
  * rerouting of the 2 nearest free drones toward the estimated survivor position,
  * battery delegation (a drone under 20 % hovers; the nearest drone above 40 %
    takes over its position),
  * camera confirmation (gimbal pointed along the DoA, simulated detector) and a
    rescue package written to the output folder.

This is the WP-0 version: behaviour is still largely rule-based. WP-4 replaces
the patrol with a learned GNN-PPO policy.

Coordinate frames
-----------------
All positions used by the mission logic, the observations, the victims and the
telemetry are in the shared **world NED frame** (origin = PlayerStart). AirSim
reports each vehicle in its own spawn-relative frame, so readings are converted
with ``swarmsar.sim.frames``. See that module for details.

Ground truth
------------
Victim positions are ground truth and are used only for (a) the simulated
sensors (audio, detector), (b) episode bookkeeping and metrics, and (c) the
legacy shaping reward. Decisions (locking, rerouting, confirmation attempts,
the reported rescue position) use only sensor estimates.

Observation (24,) per drone
  Ego  [0:12]: x, y, z, vx, vy, vz, battery, search_state, doa_angle,
               lidar_left, lidar_center, lidar_right
  Nbr [12:24]: 4 × (x, y, z) of the other drones, sorted by drone ID
Action (3,) per drone: [vx, vy, yaw_rate] ∈ [-1, 1]
"""

from __future__ import annotations

import itertools
import json
import math
import os
import time
from datetime import datetime, timezone
from enum import IntEnum
from typing import Dict, List, Optional, Tuple

import numpy as np

from swarmsar import paths
from swarmsar.env.sensors import SwarmSensorSuite
from swarmsar.env.smooth_movement import create_movement_manager
from swarmsar.perception.audio.simulator import AudioSimulator
from swarmsar.perception.vision.simulated_detector import YoloDetector
from swarmsar.reporting.rescue_package import RescuePackageManager
from swarmsar.sim import frames
from swarmsar.sim.airsim_client import airsim, connect
from swarmsar.sim.scene import SceneController, sample_ground_positions


class SearchState(IntEnum):
    """Per-drone mission state. Stored as a float in the observation vector."""

    PATROL = 0
    AUDIO_LOCK = 1
    VISUAL_CONFIRM = 2


# ══════════════════════════════════════════════════════════════════════════════
class DisasterEnv:
    """Multi-agent environment: 5 drones cooperate to find and confirm survivors."""

    DRONE_IDS = ["Drone1", "Drone2", "Drone3", "Drone4", "Drone5"]
    PATROL_SECTORS_DEG = [0.0, 72.0, 144.0, 216.0, 288.0]
    # Starting positions (world frame): START_RADIUS out along each drone's own patrol
    # sector, so the swarm fans out without any drone crossing another's path
    # (11.8 m apart). The previous fixed square layout made some drones fly through
    # the group to reach their sector and caused mid-air collisions at start.
    START_RADIUS = 10.0
    START_POSITIONS = [
        (r * math.cos(math.radians(a)), r * math.sin(math.radians(a)))
        for a, r in zip(PATROL_SECTORS_DEG, [START_RADIUS] * len(PATROL_SECTORS_DEG), strict=True)
    ]

    CRUISE_ALT       = -25.0   # m (NED, negative = up); clears tall pines in LandscapeMountains
    ALT_TOLERANCE    = 10.0    # m; outside CRUISE_ALT ± this the altitude penalty applies
    MAX_SPEED        = 15.0    # m/s horizontal
    MAX_YAW          = 45.0    # deg/s
    APPROACH_SPEED   = 10.0    # m/s when homing
    PATROL_SPEED     = 12.0    # m/s star-sweep rate
    PATROL_RADIUS    = 140.0   # m, hard boundary around the world origin
    PATROL_INNER_RADIUS = 15.0  # m, star sweep turns back outward here
    # Each velocity command is held this long. It must exceed one control-loop period
    # (~0.12 s with 5 drones on a laptop) or the drone coasts to a stop between commands;
    # the next command replaces it anyway.
    COMMAND_HOLD_S   = 0.5
    SEPARATION_DIST  = 14.0    # m, minimum inter-drone distance
    HARD_SEPARATION  = 6.0     # m, the distance drones are braked to; nearer than this they back away
    # Measured in AirSim (54 000 steps): a drone accelerates by about (command - speed) / 5 s, so a zero command
    # does not stop it. Speed toward another drone is limited to what can be shed in half the distance left, and a
    # drone above its limit gets a reverse command.
    BRAKE_GAIN       = 0.5     # 1/s, limit close to HARD_SEPARATION (and the back-away speed inside it)
    BRAKE_RANGE      = 35.0    # m, no braking for drones further away (12 m/s closing needs about 24 m)
    BRAKE_DECEL      = 1.5     # m/s^2 each drone is assumed to brake with
    BRAKE_OVERDRIVE  = 3.0     # reverse command per m/s of actual speed above the limit
    SIDESTEP_MAX     = 3.0     # m/s to the right when braking, so drones meeting head-on pass each other
    MIN_GROUND_CLEAR = 12.0    # m, pull up if ground is closer than this
    BATTERY_DELEGATE = 20.0    # %, trigger energy delegation
    BATTERY_HEALTHY  = 40.0    # %, minimum battery to take over a task
    N_REROUTE_DRONES = 2
    RECOVERY_STEPS   = 15      # hover steps after a collision
    CONFIRM_RANGE    = 15.0    # m, start camera confirmation when the audio range estimate is below this
    LOCK_TIMEOUT     = 30      # steps without a VAD hit before an audio lock is dropped
    REROUTE_ARRIVE   = 4.0     # m, rerouted drone is released this close to its target
    REROUTE_RELEASE  = 25.0    # m, after a rescue, release reroutes aimed within this of it
    NUM_VICTIMS      = 3
    VICTIM_RADIUS    = (20.0, 120.0)  # m, victims spawn in this ring around the origin

    def __init__(self, ip: str = "127.0.0.1", lidar_name: str = "LidarSensor1",
                 seed: Optional[int] = None, scenario: Optional[str] = None):
        # Disaster scenario from configs/scenarios.yaml, built in the Unreal map by
        # SceneController.apply_scenario. None (default) leaves the scene exactly as before.
        self.scenario = scenario
        self.scenario_info: Optional[dict] = None
        self.drone_ids = list(self.DRONE_IDS)
        self.rng = np.random.default_rng(seed)

        self.max_steps = 1500
        self.grid_size = 150      # coverage grid: 150 × 2 m = 300 m square
        self.cell_size = 2.0

        # ── Subsystems ─────────────────────────────────────────────────────
        self.audio_sim = AudioSimulator(acoustic_radius=60.0, noise_std_deg=5.0)
        self.yolo      = YoloDetector()
        self.rescue_pm = RescuePackageManager()

        self.victims: List[Tuple[float, float]] = []
        self.rescued_indices: List[int] = []

        self.current_step = 0
        self.current_episode = 0
        self._reset_state()

        # ── AirSim connection ───────────────────────────────────────────────
        self.client = connect(ip=ip)
        print("[DisasterEnv] Connected to AirSim")
        try:
            settings_text = self.client.getSettingsString()
        except Exception:
            settings_text = ""
        # The swarm is whatever settings.json defines (1/3/5/7/10-drone templates);
        # fall back to DRONE_IDS when the settings name no vehicles.
        names = frames.vehicle_names_from_settings_string(settings_text)
        if names and names != self.drone_ids:
            self.drone_ids = names
            self._reset_state()
        print(f"[DisasterEnv] Drones: {self.drone_ids}")
        self.spawn = frames.spawn_offsets_from_settings_string(settings_text, self.drone_ids)
        print(f"[DisasterEnv] Spawn offsets (world NED): {self.spawn}")

        self.scene = SceneController(self.client)
        self.victim_actors: List[str] = []
        print(f"[DisasterEnv] Victim actors in map: {len(self.scene.victim_actors)}")

        self.sensors: Dict[str, SwarmSensorSuite] = {
            d: SwarmSensorSuite(self.client, d, lidar_name=lidar_name) for d in self.drone_ids
        }
        self.sensor_status = self._probe_sensors(lidar_name)
        self.movement_managers = {d: create_movement_manager(self.client, d) for d in self.drone_ids}

    # ── State containers ───────────────────────────────────────────────────────
    def _reset_state(self) -> None:
        ids = self.drone_ids
        self.coverage_map    = np.zeros((self.grid_size, self.grid_size))
        self.batteries       = {d: 100.0 for d in ids}
        self.search_states   = {d: SearchState.PATROL for d in ids}
        self.doa_angles      = {d: 0.0 for d in ids}
        self.range_est       = {d: float("inf") for d in ids}
        self._lock_silence   = {d: 0 for d in ids}
        self.reroute_targets: Dict[str, Tuple[float, float]] = {}
        self.delegated       = {d: False for d in ids}
        self._positions      = {d: [0.0, 0.0, 0.0] for d in ids}
        self._velocities     = {d: [0.0, 0.0, 0.0] for d in ids}
        self._step_rewards   = {d: 0.0 for d in ids}
        self._recovering     = {d: 0 for d in ids}
        self._patrol_hdg     = {d: math.radians(self.PATROL_SECTORS_DEG[i % 5]) for i, d in enumerate(ids)}
        self._patrol_r       = {d: 10.0 for d in ids}
        self._patrol_dir     = {d: 1 for d in ids}
        self.collision_count = {d: 0 for d in ids}
        self._last_collision_ts: Dict[str, int] = {}
        self.delegation_events = 0
        self.rescue_log: List[dict] = []

    @property
    def positions(self) -> Dict[str, List[float]]:
        """Latest world-frame position of every drone."""
        return self._positions

    def coverage_fraction(self) -> float:
        return float(np.sum(self.coverage_map)) / (self.grid_size ** 2)

    def _probe_sensors(self, lidar_name: str) -> Dict[str, bool]:
        """Check once which optional sensors exist, and say so if they don't."""
        d0 = self.drone_ids[0]
        status = {"lidar": False, "distance": False}
        try:
            data = self.client.getLidarData(lidar_name=lidar_name, vehicle_name=d0)
            status["lidar"] = bool(data and len(data.point_cloud) >= 3)
        except Exception:
            pass
        try:
            data = self.client.getDistanceSensorData(vehicle_name=d0)
            status["distance"] = bool(data and data.distance > 0)
        except Exception:
            pass
        if not status["lidar"]:
            print(f"[DisasterEnv] WARNING: no '{lidar_name}' LiDAR data, obstacle evasion is inactive.")
        if not status["distance"]:
            print("[DisasterEnv] WARNING: no distance sensor, terrain following is inactive.")
        return status

    def close(self) -> None:
        for d in self.drone_ids:
            try:
                self.client.enableApiControl(False, vehicle_name=d)
            except Exception:
                pass

    # ── Retry wrapper ──────────────────────────────────────────────────────────
    def _call_airsim(self, func, *args, **kwargs):
        for i in range(3):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                if "timeout" in str(e).lower() and i < 2:
                    time.sleep(0.1)
                    continue
                raise

    def _read_state(self, drone: str):
        """Return (multirotor state, world position, velocity)."""
        s = self._call_airsim(self.client.getMultirotorState, vehicle_name=drone)
        p = s.kinematics_estimated.position
        v = s.kinematics_estimated.linear_velocity
        world = frames.local_to_world((p.x_val, p.y_val, p.z_val), self.spawn[drone])
        return s, list(world), [v.x_val, v.y_val, v.z_val]

    # ── Curriculum (kept for the legacy trainer) ───────────────────────────────
    def set_curriculum(self, episode: int) -> None:
        self.current_episode = episode

    # ══════════════════════════════════════════════════════════════════════════
    # RESET
    # ══════════════════════════════════════════════════════════════════════════
    def reset(self):
        self.current_step = 0
        self._reset_state()

        slots = self.start_slots = self._assign_start_slots()
        for d in self.drone_ids:      # same draw order as before, so a seed keeps its victims
            base = self.PATROL_SECTORS_DEG[slots[d] % 5]
            self._patrol_hdg[d] = math.radians(base + self.rng.uniform(-15.0, 15.0))

        self.rescued_indices = []
        self.victims = []
        if self.scene.available:
            # SwarmSAR_Mountain: victims on the valley floor, real mannequins moved there
            self.victims = sample_ground_positions(self.scene.grid, self.NUM_VICTIMS,
                                                   self.VICTIM_RADIUS, self.rng)
        r_min, r_max = self.VICTIM_RADIUS
        while len(self.victims) < self.NUM_VICTIMS:
            dist = self.rng.uniform(r_min, r_max)
            angle = self.rng.uniform(0, 2 * math.pi)
            self.victims.append((dist * math.cos(angle), dist * math.sin(angle)))
        self.audio_sim.set_survivor_positions(self.victims)

        self.client.reset()
        time.sleep(0.5)
        # Demo only (off by default): fixed sun hour so the ground is lit; see unreal/SETUP.md.
        demo_sun = os.environ.get("SWARMSAR_DEMO_SUN")
        if demo_sun:
            self.scene.set_time_of_day(float(demo_sun))
        if self.scenario is None:
            self.victim_actors = self.scene.place_victims(self.victims, self.rng)
        else:
            self.scenario_info = self.scene.apply_scenario(self.scenario, self.rng, victims=self.victims)
            self.victim_actors = [v["actor"] for v in self.scenario_info["victims"]]
        for drone in self.drone_ids:
            self.client.enableApiControl(True, vehicle_name=drone)

        futures = [self.client.takeoffAsync(vehicle_name=d) for d in self.drone_ids]
        for f in futures:
            f.join()

        # Spread to the start positions (given in world frame → convert per drone)
        futures = []
        for drone in self.drone_ids:
            wx, wy = self.START_POSITIONS[slots[drone] % len(self.START_POSITIONS)]
            lx, ly, lz = frames.world_to_local((wx, wy, self.CRUISE_ALT), self.spawn[drone])
            futures.append(self.client.moveToPositionAsync(lx, ly, lz, velocity=3.0, vehicle_name=drone))
        for f in futures:
            f.join()

        # Ignore contacts from spawning/takeoff: only collisions after this point count.
        self._last_collision_ts = {}
        for drone in self.drone_ids:
            try:
                self._last_collision_ts[drone] = self.client.simGetCollisionInfo(vehicle_name=drone).time_stamp
            except Exception:
                self._last_collision_ts[drone] = 0
        self._draw_victims()
        print(f"[DisasterEnv] Swarm airborne. {len(self.victims)} victims placed.")
        return self._get_obs()

    def _assign_start_slots(self) -> Dict[str, int]:
        """Give each drone the start slot that makes the fan-out paths shortest (least squares over
        the spawn positions), so drones do not fly through each other. Assigning slots by drone
        number made paths cross with a grid spawn (measured 2026-11-23: 11-16 drone-drone contacts
        per start). With more than 5 drones the slots repeat, as before."""
        n = len(self.drone_ids)
        slots = list(range(n))
        pos = [self.spawn[d][:2] for d in self.drone_ids]
        tgt = [self.START_POSITIONS[k % len(self.START_POSITIONS)] for k in range(n)]
        cost = np.array([[(px - tx) ** 2 + (py - ty) ** 2 for tx, ty in tgt] for px, py in pos])
        if n <= 7:
            slots = list(min(itertools.permutations(range(n)),
                             key=lambda q: sum(cost[i, q[i]] for i in range(n))))
        else:                      # greedy for big swarms: nearest pairs first
            free_d, free_s, slots = set(range(n)), set(range(n)), [0] * n
            while free_d:
                i, k = min(((i, k) for i in free_d for k in free_s), key=lambda q: cost[q])
                slots[i] = k
                free_d.remove(i)
                free_s.remove(k)
        return dict(zip(self.drone_ids, slots, strict=True))

    def _draw_victims(self) -> None:
        """Draw victim markers (debug visualisation only; simPlotPoints uses world NED)."""
        try:
            self.client.simFlushPersistentMarkers()
        except Exception:
            pass
        pts, colors = [], []
        for i, (vx, vy) in enumerate(self.victims):
            rescued = i in self.rescued_indices
            pts.append(airsim.Vector3r(vx, vy, 1.0))
            colors += [0.15, 1.0, 0.3, 1.0] if rescued else [1.0, 0.15, 0.15, 1.0]
            try:
                self.client.simPlotStrings(
                    ["RESCUED" if rescued else f"VICTIM {i + 1}"], [airsim.Vector3r(vx, vy, 4.0)],
                    scale=3.0, color_rgba=[1.0, 0.3, 0.3, 1.0], duration=-1)
            except Exception:
                pass
        try:
            self.client.simPlotPoints(pts, colors, size=45.0, duration=-1, is_persistent=True)
        except Exception as e:
            print(f"[DisasterEnv] simPlotPoints warning: {e}")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP
    # ══════════════════════════════════════════════════════════════════════════
    def step(self, action_dict: dict):
        self._check_battery_delegation()

        for drone, raw_action in action_dict.items():
            if drone not in self.drone_ids or self.delegated[drone]:
                continue
            if self._recovering[drone] > 0:
                self._recovering[drone] -= 1
                try:
                    self.client.hoverAsync(vehicle_name=drone)
                except Exception:
                    pass
                continue

            pos = self._positions[drone]
            if drone in self.reroute_targets:
                self._execute_reroute(drone)
            elif self.search_states[drone] in (SearchState.AUDIO_LOCK, SearchState.VISUAL_CONFIRM):
                self._execute_audio_lock_nav(drone, pos)
            else:
                self._execute_patrol(drone, pos, raw_action)

        time.sleep(0.05)
        self.current_step += 1
        obs = self._get_obs()   # refreshes self._positions / self._velocities (world frame)

        rewards, dones, infos = {}, {}, {}
        time_up = self.current_step >= self.max_steps

        for drone in self.drone_ids:
            pos = self._positions[drone]
            vel = self._velocities[drone]
            info = infos.setdefault(drone, {})

            # Nearest un-rescued victim (ground truth: metrics + legacy shaping only)
            dist_surv = min(
                (math.hypot(pos[0] - vx, pos[1] - vy)
                 for i, (vx, vy) in enumerate(self.victims) if i not in self.rescued_indices),
                default=float("inf"),
            )

            self._update_coverage_map(pos[0], pos[1])
            collision = self._call_airsim(self.client.simGetCollisionInfo, vehicle_name=drone)
            # has_collided stays set after any contact (including settling on the ground at
            # spawn); only a newer time_stamp is a new collision.
            new_contact = bool(collision.has_collided) and \
                collision.time_stamp > self._last_collision_ts.get(drone, 0)
            if new_contact:
                self._last_collision_ts[drone] = collision.time_stamp
            is_collision = new_contact and self._recovering[drone] == 0
            if is_collision:
                self._handle_collision(drone)

            self._update_audio(drone, pos)

            # ── Reward (legacy shaping; replaced by the paper's reward in WP-4) ─
            reward = 0.0
            if math.isfinite(dist_surv):
                reward += (50.0 - dist_surv) * 0.1
            reward -= 0.005 * (vel[0] ** 2 + vel[1] ** 2)
            if abs(pos[2] - self.CRUISE_ALT) > self.ALT_TOLERANCE:
                reward -= 5.0
            reward += self._step_rewards[drone]

            # ── Visual confirmation, triggered by the audio range estimate ─────
            if (self.search_states[drone] in (SearchState.AUDIO_LOCK, SearchState.VISUAL_CONFIRM)
                    and self.range_est[drone] < self.CONFIRM_RANGE):
                self.search_states[drone] = SearchState.VISUAL_CONFIRM
                reward += self._attempt_visual_confirmation(drone, pos, info)

            if is_collision:
                reward -= 100.0
            rewards[drone] = reward
            dones[drone] = time_up
            info.update({
                "battery": self.batteries[drone],
                "dist": dist_surv,
                "coverage": self.coverage_fraction(),
                "collision": is_collision,
                "state": int(self.search_states[drone]),
            })

        all_rescued = len(self.rescued_indices) == len(self.victims)
        dones["__all__"] = time_up or all_rescued
        self._write_telemetry()
        return obs, rewards, dones, infos

    # ── Per-step helpers ───────────────────────────────────────────────────────
    def _handle_collision(self, drone: str) -> None:
        """Lift the drone 10 m clear and hover for RECOVERY_STEPS. Other drones carry on."""
        print(f"  [{drone}] COLLISION - emergency vertical lift")
        self.collision_count[drone] += 1
        self._recovering[drone] = self.RECOVERY_STEPS
        self.search_states[drone] = SearchState.PATROL
        try:
            # simSetVehiclePose works in the vehicle's own frame, so use the local pose
            state = self.client.getMultirotorState(vehicle_name=drone)
            p = state.kinematics_estimated.position
            pose = airsim.Pose(airsim.Vector3r(p.x_val, p.y_val, p.z_val - 10.0),
                               state.kinematics_estimated.orientation)
            self.client.simSetVehiclePose(pose, True, vehicle_name=drone)
        except Exception:
            pass

    def _update_audio(self, drone: str, pos: List[float]) -> None:
        """Run the audio pipeline for one drone and update its lock state."""
        if self._recovering[drone] > 0 or self.delegated[drone]:
            return
        detected, doa = self.audio_sim.detect_doa(pos[0], pos[1])
        if detected:
            self.doa_angles[drone] = doa
            self.range_est[drone] = self.audio_sim.get_range_estimate()
            self._lock_silence[drone] = 0
            if self.search_states[drone] == SearchState.PATROL:
                self.search_states[drone] = SearchState.AUDIO_LOCK
                est = self._estimate_source(drone)
                print(f"  [{drone}] AUDIO_LOCK at ({pos[0]:.1f}, {pos[1]:.1f}) "
                      f"DoA={math.degrees(doa):.1f}deg range~{self.range_est[drone]:.1f}m")
                self._reroute_nearby_drones(est[0], est[1], exclude=drone)
        elif self.search_states[drone] != SearchState.PATROL:
            self._lock_silence[drone] += 1
            if self._lock_silence[drone] >= self.LOCK_TIMEOUT:
                print(f"  [{drone}] audio lock lost, back to patrol")
                self.search_states[drone] = SearchState.PATROL
                self.range_est[drone] = float("inf")

    def _estimate_source(self, drone: str) -> Tuple[float, float]:
        """Survivor position estimated from this drone's DoA bearing and range estimate."""
        px, py, _ = self._positions[drone]
        r = self.range_est[drone]
        r = r if math.isfinite(r) else self.audio_sim.acoustic_radius
        doa = self.doa_angles[drone]
        return px + r * math.cos(doa), py + r * math.sin(doa)

    def _execute_patrol(self, drone: str, pos: List[float], raw_action) -> None:
        """Scripted star-sweep patrol; the policy action adds up to ±3 m/s and the yaw rate."""
        hdg = self._patrol_hdg[drone]
        self._patrol_r[drone] += self._patrol_dir[drone] * (self.PATROL_SPEED * 0.1)
        # Turn to the next 15° spoke only when the sweep actually reverses. (Checking the
        # bounds without the direction re-rotated the heading every step while the radius
        # was still inside the inner bound, which skewed every sector by ~60° at start.)
        if self._patrol_dir[drone] == 1 and self._patrol_r[drone] >= self.PATROL_RADIUS:
            self._patrol_dir[drone] = -1
            self._patrol_hdg[drone] += math.radians(15.0)
        elif self._patrol_dir[drone] == -1 and self._patrol_r[drone] <= self.PATROL_INNER_RADIUS:
            self._patrol_dir[drone] = 1
            self._patrol_hdg[drone] += math.radians(15.0)

        tgt_x = self._patrol_r[drone] * math.cos(hdg)
        tgt_y = self._patrol_r[drone] * math.sin(hdg)
        dx, dy = tgt_x - pos[0], tgt_y - pos[1]
        dist_tgt = math.hypot(dx, dy)
        if dist_tgt > 1.0:
            vx_cmd = dx / dist_tgt * self.PATROL_SPEED
            vy_cmd = dy / dist_tgt * self.PATROL_SPEED
        else:
            vx_cmd = vy_cmd = 0.0

        vx_cmd += float(raw_action[0]) * 3.0
        vy_cmd += float(raw_action[1]) * 3.0
        yaw_cmd = float(raw_action[2]) * self.MAX_YAW
        z_cmd = self._compute_terrain_z(drone, pos[2])

        vx_cmd, vy_cmd = self._apply_lidar_evasion(drone, vx_cmd, vy_cmd, self.PATROL_SPEED)

        d_orig = math.hypot(pos[0], pos[1])
        if d_orig > self.PATROL_RADIUS:
            hb = math.atan2(-pos[1], -pos[0])
            corr = min(1.0, (d_orig - self.PATROL_RADIUS) / 20.0)
            vx_cmd = vx_cmd * (1 - corr) + self.PATROL_SPEED * math.cos(hb) * corr
            vy_cmd = vy_cmd * (1 - corr) + self.PATROL_SPEED * math.sin(hb) * corr

        sx, sy = self._separation_velocity(drone, pos)
        vx_cmd, vy_cmd = self._clamp_speed(vx_cmd + sx, vy_cmd + sy)
        vx_cmd, vy_cmd = self._no_closing(drone, pos, vx_cmd, vy_cmd)

        self._send_velocity(drone, vx_cmd, vy_cmd, z_cmd,
                            airsim.YawMode(is_rate=True, yaw_or_rate=yaw_cmd))

    def _send_velocity(self, drone: str, vx: float, vy: float, z_world: float, yaw_mode) -> None:
        """Send a velocity command with a world-frame altitude target, and drain the battery."""
        z_local = z_world - self.spawn[drone][2]
        self.movement_managers[drone].move_by_velocity_z_smooth(
            vx=vx, vy=vy, z=z_local, duration=self.COMMAND_HOLD_S, yaw_mode=yaw_mode)
        effort = min(abs(vx) + abs(vy), 10.0)
        self.batteries[drone] -= 0.01 + 0.003 * effort

    def _clamp_speed(self, vx: float, vy: float) -> Tuple[float, float]:
        spd = math.hypot(vx, vy)
        if spd > self.MAX_SPEED:
            return vx / spd * self.MAX_SPEED, vy / spd * self.MAX_SPEED
        return vx, vy

    def _apply_lidar_evasion(self, drone: str, vx: float, vy: float, speed: float) -> Tuple[float, float]:
        if not self.sensor_status.get("lidar"):
            return vx, vy
        lidar = self.sensors[drone].lidar
        level = lidar.obstacle_level()
        if level == 0:
            return vx, vy
        ev_x, ev_y = lidar.evasion_vector()
        if level == 2:   # DANGER
            return ev_x * speed, ev_y * speed
        return vx + ev_x * 3.0, vy + ev_y * 3.0   # WARNING

    # ══════════════════════════════════════════════════════════════════════════
    # VISUAL CONFIRMATION
    # ══════════════════════════════════════════════════════════════════════════
    def _attempt_visual_confirmation(self, drone: str, pos: List[float], info: dict) -> float:
        """Point the gimbal along the DoA, grab a frame, run the detector.

        On a confirmed, not-yet-rescued victim: record the rescue, save one rescue
        package with the *estimated* survivor position, release assisting drones.
        Returns the rescue bonus.
        """
        doa = self.doa_angles[drone]
        try:
            cam_pose = airsim.Pose(airsim.Vector3r(0, 0, 0), YoloDetector.compute_gimbal_quaternion(doa))
            self.client.simSetCameraPose("0", cam_pose, vehicle_name=drone)
            responses = self.client.simGetImages(
                [airsim.ImageRequest("0", airsim.ImageType.Scene, False, False)], vehicle_name=drone)
        except Exception as exc:
            print(f"  [{drone}] camera error: {exc}")
            return 0.0
        if not responses:
            return 0.0

        # Which victim is the camera looking at? (simulator-side ground truth)
        victim_idx, victim_dist = -1, float("inf")
        for idx, (vx, vy) in enumerate(self.victims):
            if idx in self.rescued_indices:
                continue
            d = math.hypot(vx - pos[0], vy - pos[1])
            if d < victim_dist:
                victim_idx, victim_dist = idx, d
        if victim_idx == -1:
            return 0.0

        confirmed, conf = self.yolo.process_frame(
            image_response=responses[0],
            distance_to_target=victim_dist,
            doa_angle_rad=doa,
            camera_yaw_rad=doa,
        )
        if not confirmed:
            return 0.0

        true_xy = self.victims[victim_idx]
        est_xy = self._estimate_source(drone)
        self.rescued_indices.append(victim_idx)
        self.audio_sim.set_survivor_positions(
            [v for i, v in enumerate(self.victims) if i not in self.rescued_indices])
        err = math.hypot(est_xy[0] - true_xy[0], est_xy[1] - true_xy[1])
        print(f"  [{drone}] RESCUE CONFIRMED: victim {victim_idx + 1}, "
              f"estimated ({est_xy[0]:.1f}, {est_xy[1]:.1f}), error {err:.1f} m")

        self.rescue_pm.save_package(
            drone_id=drone,
            survivor_xy=est_xy,
            doa_angle_rad=doa,
            yolo_conf=conf,
            audio_snippet=self.audio_sim.get_audio_snippet(),
            step=self.current_step,
            episode=self.current_episode,
            image_response=responses[0],
            yolo_detector=self.yolo,
        )
        self.rescue_log.append({
            "step": self.current_step, "drone": drone, "victim": victim_idx,
            "estimated_xy": est_xy, "true_xy": true_xy, "localisation_error_m": err,
            "confidence": conf,
        })
        info.update({"rescue": True, "yolo_conf": conf, "survivor_xy": est_xy,
                     "victim_index": victim_idx, "localisation_error_m": err})

        self.search_states[drone] = SearchState.PATROL
        self.doa_angles[drone] = 0.0
        self.range_est[drone] = float("inf")
        for d, (tx, ty) in list(self.reroute_targets.items()):
            if math.hypot(tx - est_xy[0], ty - est_xy[1]) < self.REROUTE_RELEASE:
                del self.reroute_targets[d]
                print(f"  [{d}] rescue complete, released back to patrol")
        self._draw_victims()
        return 200.0

    def _compute_terrain_z(self, drone: str, current_z: float) -> float:
        """World-frame altitude target keeping MIN_GROUND_CLEAR above terrain."""
        z_cmd = self.CRUISE_ALT
        if self.sensor_status.get("distance"):
            clr = self.sensors[drone].distance.get_clearance()
            if clr < self.MIN_GROUND_CLEAR:
                target_z = (current_z + clr) - self.MIN_GROUND_CLEAR - 4.0
                z_cmd = min(target_z, self.CRUISE_ALT)
            else:
                z_cmd = min(self.CRUISE_ALT, current_z + 1.0)
        return z_cmd

    # ══════════════════════════════════════════════════════════════════════════
    # SWARM REROUTING
    # ══════════════════════════════════════════════════════════════════════════
    def _reroute_nearby_drones(self, target_x: float, target_y: float, exclude: str) -> None:
        """Send the N_REROUTE_DRONES nearest free drones toward the estimated survivor."""
        candidates = []
        for d in self.drone_ids:
            if d == exclude or self.delegated[d] or d in self.reroute_targets:
                continue
            if self.search_states[d] != SearchState.PATROL:
                continue
            px, py, _ = self._positions[d]
            candidates.append((math.hypot(px - target_x, py - target_y), d))
        candidates.sort(key=lambda x: x[0])
        for _, d in candidates[: self.N_REROUTE_DRONES]:
            self.reroute_targets[d] = (target_x, target_y)
            print(f"[DisasterEnv] Re-routing {d} -> ({target_x:.1f}, {target_y:.1f})")

    def _execute_audio_lock_nav(self, drone: str, pos: List[float]) -> None:
        """Fly along the latest DoA bearing; slow down near the source to hover for the camera."""
        doa = self.doa_angles[drone]
        speed = self.APPROACH_SPEED
        if self.search_states[drone] == SearchState.VISUAL_CONFIRM:
            # Keep creeping (≥ 2 m/s) so an under-estimated range can't stall the drone
            speed = min(self.APPROACH_SPEED, max(2.0, self.range_est[drone]))
        vx_cmd, vy_cmd = speed * math.cos(doa), speed * math.sin(doa)
        z_cmd = self._compute_terrain_z(drone, pos[2])
        vx_cmd, vy_cmd = self._apply_lidar_evasion(drone, vx_cmd, vy_cmd, self.APPROACH_SPEED)

        heading = doa
        if math.hypot(pos[0], pos[1]) > self.PATROL_RADIUS:
            heading = math.atan2(-pos[1], -pos[0])
            vx_cmd = self.APPROACH_SPEED * math.cos(heading)
            vy_cmd = self.APPROACH_SPEED * math.sin(heading)

        # Same separation as patrol and reroute: without it several drones that hear one victim
        # fly at full approach speed to the same point (measured: drone-drone collision there).
        sx, sy = self._separation_velocity(drone, pos)
        vx_cmd, vy_cmd = self._clamp_speed(vx_cmd + sx, vy_cmd + sy)
        vx_cmd, vy_cmd = self._no_closing(drone, pos, vx_cmd, vy_cmd)

        self._send_velocity(drone, vx_cmd, vy_cmd, z_cmd,
                            airsim.YawMode(is_rate=False, yaw_or_rate=math.degrees(heading)))

    def _separation_velocity(self, drone: str, pos: List[float]) -> Tuple[float, float]:
        """Repulsion velocity keeping drones SEPARATION_DIST apart."""
        sep_vx = sep_vy = 0.0
        for other in self.drone_ids:
            if other == drone:
                continue
            op = self._positions[other]
            dist = math.hypot(pos[0] - op[0], pos[1] - op[1])
            if 0.5 < dist < self.SEPARATION_DIST:
                strength = (self.SEPARATION_DIST - dist) / self.SEPARATION_DIST * 4.0
                sep_vx += (pos[0] - op[0]) / dist * strength
                sep_vy += (pos[1] - op[1]) / dist * strength
        return sep_vx, sep_vy

    def _no_closing(self, drone: str, pos: List[float], vx: float, vy: float) -> Tuple[float, float]:
        """Limit the command's speed toward each other drone so it can stop at HARD_SEPARATION.

        Nearer than that the limit is negative: the drone backs away. Braking drones also step to
        their right (same side for both), so two that meet head-on pass instead of stopping face to face.
        """
        near, own = [], self._velocities.get(drone, (0.0, 0.0, 0.0))
        for other in self.drone_ids:
            if other == drone:
                continue
            op = self._positions[other]
            dx, dy = op[0] - pos[0], op[1] - pos[1]
            dist = math.hypot(dx, dy)
            if 1e-6 < dist < self.BRAKE_RANGE:
                ux, uy, gap = dx / dist, dy / dist, dist - self.HARD_SEPARATION
                limit = self.BRAKE_GAIN * gap
                if gap > 0.0:
                    limit = min(limit, math.sqrt(self.BRAKE_DECEL * gap))
                over = own[0] * ux + own[1] * uy - limit
                if over > 0.0:
                    limit -= self.BRAKE_OVERDRIVE * over
                near.append((ux, uy, limit))
        step = 0.0
        for ux, uy, limit in near:
            cut = vx * ux + vy * uy - limit
            if cut > 0.0:
                side = min(cut, self.SIDESTEP_MAX)
                if side > step:                              # one sidestep, for the strongest braking
                    step, sx, sy = side, uy, -ux
        if step > 0.0:
            vx, vy = vx + step * sx, vy + step * sy
        for _ in range(3):                                   # a cut for one drone can undo another's
            for ux, uy, limit in near:
                cut = vx * ux + vy * uy - limit
                if cut > 0.0:
                    vx, vy = vx - cut * ux, vy - cut * uy
        return self._clamp_speed(vx, vy)

    def _execute_reroute(self, drone: str) -> None:
        """Fly a rerouted drone to its target; release it on arrival."""
        tx, ty = self.reroute_targets[drone]
        px, py, pz = self._positions[drone]
        dist = math.hypot(px - tx, py - ty)
        if dist < self.REROUTE_ARRIVE:
            del self.reroute_targets[drone]
            return
        heading = math.atan2(ty - py, tx - px)
        speed = min(self.APPROACH_SPEED, dist)
        vx_cmd, vy_cmd = speed * math.cos(heading), speed * math.sin(heading)
        z_cmd = self._compute_terrain_z(drone, pz)
        vx_cmd, vy_cmd = self._apply_lidar_evasion(drone, vx_cmd, vy_cmd, self.APPROACH_SPEED)
        sx, sy = self._separation_velocity(drone, [px, py, pz])
        vx_cmd, vy_cmd = self._clamp_speed(vx_cmd + sx, vy_cmd + sy)
        vx_cmd, vy_cmd = self._no_closing(drone, [px, py, pz], vx_cmd, vy_cmd)
        self._send_velocity(drone, vx_cmd, vy_cmd, z_cmd,
                            airsim.YawMode(is_rate=False, yaw_or_rate=math.degrees(heading)))

    # ══════════════════════════════════════════════════════════════════════════
    # ENERGY DELEGATION
    # ══════════════════════════════════════════════════════════════════════════
    def _check_battery_delegation(self) -> None:
        """A drone under BATTERY_DELEGATE hovers; the nearest drone above
        BATTERY_HEALTHY is sent to its position to take over."""
        for drone in self.drone_ids:
            if self.batteries[drone] > self.BATTERY_DELEGATE or self.delegated[drone]:
                continue
            print(f"[DisasterEnv] {drone} battery critical ({self.batteries[drone]:.1f}%), hovering")
            self.delegated[drone] = True
            self.delegation_events += 1
            self.search_states[drone] = SearchState.PATROL
            self.reroute_targets.pop(drone, None)
            try:
                self.client.hoverAsync(vehicle_name=drone)
            except Exception:
                pass

            px, py, _ = self._positions[drone]
            best_d, best_dist = None, float("inf")
            for other in self.drone_ids:
                if other == drone or self.delegated[other]:
                    continue
                if self.batteries[other] <= self.BATTERY_HEALTHY:
                    continue
                ox, oy, _ = self._positions[other]
                d = math.hypot(ox - px, oy - py)
                if d < best_dist:
                    best_dist, best_d = d, other
            if best_d is not None and best_d not in self.reroute_targets:
                self.reroute_targets[best_d] = (px, py)
                print(f"[DisasterEnv] Delegating {drone} -> {best_d} (dist {best_dist:.1f} m)")

    # ══════════════════════════════════════════════════════════════════════════
    # OBSERVATION
    # ══════════════════════════════════════════════════════════════════════════
    def _get_obs(self) -> Dict[str, np.ndarray]:
        for drone in self.drone_ids:
            try:
                _, world, vel = self._read_state(drone)
                self._positions[drone] = world
                self._velocities[drone] = vel
            except Exception:
                pass   # keep the last known values rather than inventing (0, 0, 0)

        obs = {}
        for drone in self.drone_ids:
            pos, vel = self._positions[drone], self._velocities[drone]
            if self.sensor_status.get("lidar"):
                lidar = list(self.sensors[drone].lidar.get_zones())
            else:
                lidar = [1.0, 1.0, 1.0]
            ego = pos + vel + [
                self.batteries[drone],
                float(self.search_states[drone]),
                self.doa_angles[drone],
            ] + lidar
            nbr = []
            for other in sorted(d for d in self.drone_ids if d != drone):
                nbr.extend(self._positions[other])
            obs[drone] = np.array(ego + nbr, dtype=np.float32)
        return obs

    # ══════════════════════════════════════════════════════════════════════════
    # COVERAGE MAP
    # ══════════════════════════════════════════════════════════════════════════
    def _update_coverage_map(self, x: float, y: float) -> None:
        gx = int((x / self.cell_size) + self.grid_size / 2)
        gy = int((y / self.cell_size) + self.grid_size / 2)
        x0, x1 = max(0, gx - 2), min(self.grid_size, gx + 3)
        y0, y1 = max(0, gy - 2), min(self.grid_size, gy + 3)
        if x0 < x1 and y0 < y1:
            self.coverage_map[x0:x1, y0:y1] = 1.0

    # ══════════════════════════════════════════════════════════════════════════
    # DASHBOARD TELEMETRY
    # ══════════════════════════════════════════════════════════════════════════
    def _write_telemetry(self) -> None:
        """Write a live snapshot to <output root>/live/telemetry.json for the dashboard."""
        try:
            active = [v for i, v in enumerate(self.victims) if i not in self.rescued_indices]
            labels = {SearchState.PATROL: "PATROL", SearchState.AUDIO_LOCK: "AUDIO_LOCK",
                      SearchState.VISUAL_CONFIRM: "VISUAL_CONFIRM"}
            drones_data = {}
            for drone in self.drone_ids:
                px, py, pz = self._positions[drone]
                nearest = min(active, key=lambda v: math.hypot(px - v[0], py - v[1]), default=None)
                drones_data[drone] = {
                    "pos": [round(px, 2), round(py, 2), round(pz, 2)],
                    "battery": round(self.batteries[drone], 1),
                    "state": labels[self.search_states[drone]],
                    "doa_deg": round(math.degrees(self.doa_angles[drone]), 1),
                    "delegated": self.delegated[drone],
                    "rerouting": drone in self.reroute_targets,
                    "reroute_target": list(self.reroute_targets[drone]) if drone in self.reroute_targets else None,
                    "nearest_survivor": [round(nearest[0], 2), round(nearest[1], 2)] if nearest else None,
                    "dist_to_surv": round(math.hypot(px - nearest[0], py - nearest[1]), 1) if nearest else None,
                }

            comm_range = 300.0
            edges = []
            for i, d1 in enumerate(self.drone_ids):
                for d2 in self.drone_ids[i + 1:]:
                    p1, p2 = self._positions[d1], self._positions[d2]
                    dist = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
                    if dist < comm_range:
                        edges.append({"from": d1, "to": d2, "distance_m": round(dist, 1),
                                      "signal_strength": round(1.0 - dist / comm_range, 2)})

            telemetry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "episode": self.current_episode,
                "step": self.current_step,
                "max_steps": self.max_steps,
                "coverage_pct": round(self.coverage_fraction() * 100, 1),
                "victims": [{"xy": [round(v[0], 2), round(v[1], 2)], "rescued": i in self.rescued_indices}
                            for i, v in enumerate(self.victims)],
                "drones": drones_data,
                "audio": self.audio_sim.get_telemetry(),
                "rescue_stats": self.rescue_pm.get_summary_stats(),
                "gnn_debug": {
                    "audio_locks": [d for d in self.drone_ids if self.search_states[d] != SearchState.PATROL],
                    "potential_edges": edges,
                    "reroute_active": list(self.reroute_targets.keys()),
                    "delegated_count": sum(self.delegated.values()),
                },
            }
            path = paths.telemetry_path()
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
            tmp.replace(path)   # atomic: the dashboard never reads a half-written file
        except Exception as exc:
            if self.current_step <= 1:
                print(f"[DisasterEnv] telemetry write failed: {exc}")


if __name__ == "__main__":
    env = DisasterEnv()
    first = env.reset()
    for k, v in first.items():
        print(f"Obs {k}: shape={v.shape}  dtype={v.dtype}")
    env.close()

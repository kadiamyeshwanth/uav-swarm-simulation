"""
disaster_env.py  —  Multi-Agent UAV Swarm Disaster Rescue Environment
======================================================================
AirSim-based Gymnasium-compatible environment for 5-drone cooperative SAR.

New in this version (PDF-Complete):
  ✅ GHDSS + MUSIC + VAD audio pipeline (audio_module.py)
  ✅ Camera gimbal rotates to exact MUSIC DoA azimuth (not just pitch-down)
  ✅ Evidence image saved to results/rescue_packages/ on each rescue confirm
  ✅ RescuePackageManager bundles GPS + image + audio → base station log
  ✅ Swarm re-routing: 2 nearest patrol drones steered to rescue site
  ✅ Energy delegation: low-battery (<20%) drone hovers, nearest healthy
       drone is redirected to the last known patrol goal
  ✅ Live telemetry.json written every step for dashboard

Observation (24,):
  Ego [0:12]: x, y, z, vx, vy, vz, battery, search_state, doa_angle,
              lidar_left, lidar_center, lidar_right
  Nbr [12:24]: 4 × (nx, ny, nz) — neighbour drone positions
Action (3,):  [vx, vy, yaw_rate] ∈ [-1, 1]
"""

import sys
import os
import time
import math
import json
import asyncio
from typing import Optional, Tuple, List
import numpy as np
try:
    import gymnasium as gym
except ImportError:
    gym = None  # Optional: not needed for 3D AirSim mode
from datetime import datetime, timezone

# ── Windows asyncio fix (must be before AirSim import) ────────────────────────
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

try:
    import msgpack
    # Fix for msgpack version compatibility (newer versions have immutable C types)
    try:
        _old_unpacker_init = msgpack.Unpacker.__init__
        def _new_unpacker_init(self, *args, **kwargs):
            kwargs.pop("strict_map_key", None)
            _old_unpacker_init(self, *args, **kwargs)
        msgpack.Unpacker.__init__ = _new_unpacker_init
    except TypeError:
        pass  # Newer msgpack versions have immutable C extension types
except ImportError:
    msgpack = None  # msgpack is optional — airsim ships its own copy

import airsim

from envs.smooth_movement import DroneMovementManager, create_movement_manager
from envs.sensors import SwarmSensorSuite

# ── Add project root to path ───────────────────────────────────────────────────
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from audio.audio_module    import AudioSimulator
from vision.yolo_detector  import YoloDetector
from results.rescue_package import RescuePackageManager

# ── Dashboard telemetry file ───────────────────────────────────────────────────
_ROOT_DIR       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TELEMETRY_PATH = os.path.join(_ROOT_DIR, "dashboard", "telemetry.json")
_DASH_DIR       = os.path.join(_ROOT_DIR, "dashboard")


# ══════════════════════════════════════════════════════════════════════════════
class DisasterEnv:
    """
    Multi-Agent Environment for UAV Swarm Disaster Rescue.
    5 drones cooperate to find and visually confirm survivors.

    Key constants
    -------------
    DRONE_IDS        : 5 named multirotor vehicles in AirSim settings.json
    SPAWN_OFFSETS    : Safe starting XY offsets to prevent takeoff collisions
    CRUISE_ALT       : Fixed flight altitude (m, AirSim NED: negative = up)
    MAX_SPEED        : Maximum horizontal velocity command (m/s)
    MAX_YAW          : Maximum yaw-rate command (deg/s)
    BATTERY_DELEGATE : Battery level (%) below which delegation triggers
    BATTERY_HEALTHY  : Minimum battery (%) to be eligible as delegate
    """

    DRONE_IDS    = ["Drone1", "Drone2", "Drone3", "Drone4", "Drone5"]
    SPAWN_OFFSETS = [(-6.0, -6.0), (6.0, -6.0), (-6.0, 6.0), (6.0, 6.0), (0.0, 8.0)]

    CRUISE_ALT         = -25.0   # higher to clear tall pines in LandscapeMountains
    MAX_SPEED          = 15.0    # m/s horizontal
    MAX_YAW            = 45.0    # deg/s
    APPROACH_SPEED     = 10.0    # m/s when homing
    PATROL_SPEED       = 12.0    # m/s star-sweep explosion rate
    PATROL_RADIUS      = 140.0   # m  — hard boundary
    SEPARATION_DIST    = 14.0    # m  — minimum inter-drone distance
    MIN_GROUND_CLEAR   = 12.0    # m  — pull up if ground closer than this
    BATTERY_DELEGATE   = 20.0    # % — trigger energy delegation
    BATTERY_HEALTHY    = 40.0    # %
    REROUTE_RADIUS     = 9999.0  # m  
    N_REROUTE_DRONES   = 2       
    RECOVERY_STEPS     = 15      
    # 5 patrol sectors, 72 deg apart — each drone owns one (spread = no clustering)
    PATROL_SECTORS_DEG = [0.0, 72.0, 144.0, 216.0, 288.0]

    def __init__(self):
        self.drone_ids    = self.DRONE_IDS

        self.max_steps    = 1500  # Increased for larger map exploration
        self.grid_size    = 150   # 300m range (150 * 2m cells)
        self.cell_size    = 2.0

        # ── Subsystems ─────────────────────────────────────────────────────
        self.audio_sim    = AudioSimulator(acoustic_radius=60.0, noise_std_deg=5.0)
        self.yolo         = YoloDetector()
        self.rescue_pm    = RescuePackageManager()
        
        # ── Multiple Victim Tracking ───────────────────────────────────────
        self.victims: List[Tuple[float, float]] = []
        self.rescued_indices: List[int] = []

        # ── Runtime state (populated by reset()) ───────────────────────────
        self.coverage_map   = np.zeros((self.grid_size, self.grid_size))
        self.batteries      = {d: 100.0 for d in self.drone_ids}
        self.search_states  = {d:   0.0 for d in self.drone_ids}
        self.doa_angles     = {d:   0.0 for d in self.drone_ids}
        self.prev_actions   = {d: np.zeros(3) for d in self.drone_ids}
        self.current_step   =  0
        self.current_episode = 0

        # ── Swarm co-ordination state ───────────────────────────────────────
        self.reroute_targets: dict  = {}
        self.delegated: dict        = {d: False for d in self.drone_ids}
        self._positions: dict       = {d: [0.0, 0.0, 0.0] for d in self.drone_ids}
        self._step_rewards: dict    = {d: 0.0 for d in self.drone_ids}
        # Collision recovery: drone → steps remaining in recovery hover
        self._recovering      = {d: 0 for d in self.drone_ids}
        self._patrol_hdg      = {
            d: math.radians(self.PATROL_SECTORS_DEG[i])
            for i, d in enumerate(self.drone_ids)
        }
        self._patrol_r        = {d: 10.0 for d in self.drone_ids}
        self._patrol_dir      = {d: 1    for d in self.drone_ids}  # 1 = out, -1 = in

        # ── Curriculum state ────────────────────────────────────────────────
        self.goal_distance_limit = 15.0

        # ── Dashboard telemetry dir ─────────────────────────────────────────
        os.makedirs(_DASH_DIR, exist_ok=True)

        # ── AirSim connection ───────────────────────────────────────────────
        try:
            self.client = airsim.MultirotorClient(ip="127.0.0.1", timeout_value=5)
            self.client.confirmConnection()
            print("[DisasterEnv] ✅ Connected to AirSim")
        except Exception as e:
            print(f"[DisasterEnv] ❌ Could not connect to AirSim: {e}")
            print("[DisasterEnv] Please start AirSim and restart the script.")
            sys.exit(1)
        
        # ── Sensor suites (one per drone) ──────────────────────────────────
        try:
            self.sensors: dict = {
                d: SwarmSensorSuite(self.client, d, lidar_name="LidarSensor1")
                for d in self.drone_ids
            }
            print("[DisasterEnv] Sensor suites ready (LiDAR/IMU/GPS/Distance/Mag)")
        except Exception as e:
            print(f"[DisasterEnv] Sensor suite warning (non-fatal): {e}")
            self.sensors = {}

        # ── Initialize smooth movement controllers for each drone ───────────
        self.movement_managers: dict = {
            d: create_movement_manager(self.client, d) for d in self.drone_ids
        }
        print("[DisasterEnv] Movement controllers initialized (smooth mode)")

    # ── Retry wrapper ───────────────────────────────────────────────────────────
    def _call_airsim(self, func, *args, **kwargs):
        for i in range(3):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                if "timeout" in str(e).lower() and i < 2:
                    time.sleep(0.1)
                    continue
                raise

    # ── Curriculum ──────────────────────────────────────────────────────────────
    def set_curriculum(self, episode: int) -> None:
        self.current_episode = episode
        if episode < 50:
            self.goal_distance_limit = 15.0
        elif episode < 150:
            self.goal_distance_limit = 35.0
        else:
            self.goal_distance_limit = 50.0
        print(f"[DisasterEnv] Curriculum ep{episode}: max_dist={self.goal_distance_limit}m")

    # ══════════════════════════════════════════════════════════════════════════
    # RESET
    # ══════════════════════════════════════════════════════════════════════════
    def reset(self):
        self.current_step   = 0
        self.coverage_map   = np.zeros((self.grid_size, self.grid_size))
        self.batteries      = {d: 100.0 for d in self.drone_ids}
        self.search_states  = {d:   0.0 for d in self.drone_ids}
        self.doa_angles     = {d:   0.0 for d in self.drone_ids}
        self.reroute_targets  = {}
        self.delegated        = {d: False for d in self.drone_ids}
        self._step_rewards    = {d:   0.0 for d in self.drone_ids}
        self._recovering      = {d: 0     for d in self.drone_ids}
        self._patrol_r        = {d: 10.0  for d in self.drone_ids}
        self._patrol_dir      = {d: 1     for d in self.drone_ids}
        
        # Randomise sector headings slightly so drones don't follow each other
        for i, d in enumerate(self.drone_ids):
            base = self.PATROL_SECTORS_DEG[i]
            jitter = np.random.uniform(-15.0, 15.0)
            self._patrol_hdg[d] = math.radians(base + jitter)


        self.rescued_indices = []
        self.victims = []
        num_victims = 3
        spawn_radius = 120.0 # Large map radius
        
        for i in range(num_victims):
            dist = np.random.uniform(20.0, spawn_radius)
            angle = np.random.uniform(0, 2 * math.pi)
            vx = dist * math.cos(angle)
            vy = dist * math.sin(angle)
            self.victims.append((vx, vy))
            
        self.audio_sim.set_survivor_positions(self.victims)

        # Reset world physics FIRST (this clears all sim markers)
        self.client.reset()
        time.sleep(0.5)

        for drone in self.drone_ids:
            self.client.enableApiControl(True, vehicle_name=drone)

        # Parallel takeoff
        futures = [self.client.takeoffAsync(vehicle_name=d) for d in self.drone_ids]
        for f in futures: f.join()

        # Spread to safe starting positions
        futures = []
        for i, drone in enumerate(self.drone_ids):
            dx, dy = self.SPAWN_OFFSETS[i]
            futures.append(
                self.client.moveToPositionAsync(
                    dx, dy, self.CRUISE_ALT, velocity=3.0, vehicle_name=drone
                )
            )
        for f in futures: f.join()

        # Flush previous persistent markers first, then redraw victims
        # NOTE: simSpawnObject is NOT used — it crashes UE4 if the actor
        # name already exists from a prior run. simPlotPoints is always safe.
        try:
            self.client.simFlushPersistentMarkers()
        except Exception:
            pass

        dot_pts    = []
        dot_colors = []
        for i, (vx, vy) in enumerate(self.victims):
            dot_pts.append(airsim.Vector3r(vx, vy, 1.0))
            dot_colors += [1.0, 0.15, 0.15, 1.0]   # RGBA per-point

            # Float label above victim
            try:
                self.client.simPlotStrings(
                    [f"VICTIM {i+1}"],
                    [airsim.Vector3r(vx, vy, 4.0)],
                    scale=3.0,
                    color_rgba=[1.0, 0.3, 0.3, 1.0],
                    duration=-1
                )
            except Exception:
                pass
            print(f"[DisasterEnv] Victim {i+1} at ({vx:.1f}, {vy:.1f})")

        # Draw all victim dots in one batch call
        try:
            self.client.simPlotPoints(
                dot_pts, dot_colors,
                size=45.0, duration=-1, is_persistent=True
            )
        except Exception as e:
            print(f"[DisasterEnv] simPlotPoints warning: {e}")

        print(f"[DisasterEnv] Swarm airborne. {len(self.victims)} victims spawned.")
        return self._get_obs()


    # ══════════════════════════════════════════════════════════════════════════
    # STEP
    # ══════════════════════════════════════════════════════════════════════════
    def step(self, action_dict: dict):
        # ── 1. Apply energy delegation (hover low-battery drones) ──────────
        self._check_battery_delegation()

        # ── 2. Execute actions ─────────────────────────────────────────────
        for drone, raw_action in action_dict.items():
            if drone not in self.drone_ids:
                continue
            if self.delegated.get(drone, False):
                continue

            # ── Collision recovery: hover until counter expires ────────────
            if self._recovering.get(drone, 0) > 0:
                self._recovering[drone] -= 1
                try:
                    self.client.hoverAsync(vehicle_name=drone)
                except Exception:
                    pass
                continue

            pos = self._positions.get(drone, [0.0, 0.0, 0.0])

            # ── Re-routing override (rescue/battery delegation) ────────────
            if drone in self.reroute_targets:
                self._execute_reroute(drone)
                continue

            # ── AUDIO LOCK: home directly on DoA bearing ──────────────────
            if self.search_states[drone] == 1.0:
                self._execute_audio_lock_nav(drone, pos)
                continue

            # ── PATROL: Deterministic Star-Sweep logic ────────────────────
            # Guarantees victims are found fast by sweeping entire radius
            hdg = self._patrol_hdg.get(drone, 0.0)
            direction = self._patrol_dir.get(drone, 1)
            
            # Step radius outward/inward
            self._patrol_r[drone] += direction * (self.PATROL_SPEED * 0.1)
            
            if self._patrol_r[drone] >= self.PATROL_RADIUS:
                self._patrol_dir[drone] = -1
                self._patrol_hdg[drone] += math.radians(15.0)  # shift sector on return
            elif self._patrol_r[drone] <= 15.0:
                self._patrol_dir[drone] = 1
                self._patrol_hdg[drone] += math.radians(15.0)

            tgt_x = self._patrol_r[drone] * math.cos(hdg)
            tgt_y = self._patrol_r[drone] * math.sin(hdg)
            
            dx, dy = tgt_x - pos[0], tgt_y - pos[1]
            dist_tgt = math.hypot(dx, dy)
            if dist_tgt > 1.0:
                vx_cmd = (dx/dist_tgt) * self.PATROL_SPEED
                vy_cmd = (dy/dist_tgt) * self.PATROL_SPEED
            else:
                vx_cmd = vy_cmd = 0.0

            # Apply action as minor drift/correction
            vx_cmd += float(raw_action[0]) * 3.0
            vy_cmd += float(raw_action[1]) * 3.0
            yaw_cmd = float(raw_action[2]) * self.MAX_YAW
            z_cmd = self._compute_terrain_z(drone, pos[2])

            # ── LiDAR evasion in patrol ──────────────────────────────────
            if drone in self.sensors:
                ev_x, ev_y = self.sensors[drone].lidar.evasion_vector()
                obs_lvl    = self.sensors[drone].lidar.obstacle_level()
                if obs_lvl == 2:  # DANGER
                    vx_cmd = ev_x * self.PATROL_SPEED
                    vy_cmd = ev_y * self.PATROL_SPEED
                elif obs_lvl == 1:  # WARNING
                    vx_cmd += ev_x * 3.0
                    vy_cmd += ev_y * 3.0

            # ── Boundary enforcement ──────────────────────────────────────
            d_orig = math.hypot(pos[0], pos[1])
            if d_orig > self.PATROL_RADIUS:
                hb = math.atan2(-pos[1], -pos[0])
                corr = min(1.0, (d_orig - self.PATROL_RADIUS) / 20.0)
                vx_cmd = vx_cmd*(1-corr) + self.PATROL_SPEED*math.cos(hb)*corr
                vy_cmd = vy_cmd*(1-corr) + self.PATROL_SPEED*math.sin(hb)*corr
                yaw_cmd = math.degrees(hb)

            # ── Inter-drone separation ────────────────────────────────────
            sx, sy = self._separation_velocity(drone, pos)
            vx_cmd += sx
            vy_cmd += sy

            # ── Clamp to MAX_SPEED ────────────────────────────────────────
            spd = math.hypot(vx_cmd, vy_cmd)
            if spd > self.MAX_SPEED:
                vx_cmd = vx_cmd / spd * self.MAX_SPEED
                vy_cmd = vy_cmd / spd * self.MAX_SPEED

            self.movement_managers[drone].move_by_velocity_z_smooth(
                vx=vx_cmd, vy=vy_cmd, z=z_cmd, duration=0.10,
                yaw_mode=airsim.YawMode(is_rate=True, yaw_or_rate=yaw_cmd)
            )
            effort = min(abs(vx_cmd) + abs(vy_cmd), 10.0)
            self.batteries[drone] -= (0.01 + 0.003 * effort)

        time.sleep(0.05)
        self.current_step += 1
        obs = self._get_obs()

        rewards = {}
        dones   = {}
        infos   = {}

        # ── 3. Per-drone state update & reward computation ─────────────────
        for drone in self.drone_ids:
            state     = self._call_airsim(self.client.getMultirotorState, vehicle_name=drone)
            pos       = state.kinematics_estimated.position
            vel       = state.kinematics_estimated.linear_velocity
            self._positions[drone] = [pos.x_val, pos.y_val, pos.z_val]

            # Find nearest un-rescued victim for this drone
            sx, sy = 0.0, 0.0
            dist_surv = 9999.0
            for idx, (vx, vy) in enumerate(self.victims):
                if idx in self.rescued_indices:
                    continue
                d = math.hypot(pos.x_val - vx, pos.y_val - vy)
                if d < dist_surv:
                    dist_surv = d
                    sx, sy = vx, vy

            self._update_coverage_map(pos.x_val, pos.y_val)
            collision_info = self._call_airsim(self.client.simGetCollisionInfo, vehicle_name=drone)
            is_collision   = collision_info.has_collided

            # ── Collision recovery: Emergency Teleport Lift ───────────────
            if is_collision and self._recovering.get(drone, 0) == 0:
                print(f"  [{drone}] COLLISION — emergency vertical lift")
                self._recovering[drone] = self.RECOVERY_STEPS
                self.search_states[drone] = 0.0   # drop out of audio lock
                try:
                    state = self.client.getMultirotorState(vehicle_name=drone)
                    p = state.kinematics_estimated.position
                    pose = airsim.Pose(
                        airsim.Vector3r(p.x_val, p.y_val, p.z_val - 10.0), # Lift 10m safely out of trees
                        state.kinematics_estimated.orientation
                    )
                    self.client.simSetVehiclePose(pose, True, vehicle_name=drone)
                except Exception:
                    pass

            # ── Audio detection pipeline (GHDSS → MUSIC → VAD) ──────────
            if self.search_states[drone] == 0.0:
                detected, doa = self.audio_sim.detect_doa(pos.x_val, pos.y_val)
                if detected:
                    self.search_states[drone] = 1.0
                    self.doa_angles[drone]    = doa
                    print(f"  [{drone}] AUDIO_LOCK at ({pos.x_val:.1f}, {pos.y_val:.1f}) "
                          f"dist={dist_surv:.1f}m  DoA={math.degrees(doa):.1f}deg")
                    # ── SWARM SHARE: immediately reroute 2 nearest drones ──
                    # Estimate victim position from DoA + distance
                    est_vx = pos.x_val + dist_surv * math.cos(doa)
                    est_vy = pos.y_val + dist_surv * math.sin(doa)
                    self._reroute_nearby_drones(est_vx, est_vy, exclude=drone)
            elif self.search_states[drone] == 1.0:
                # Already tracking — update DoA continuously
                detected, doa = self.audio_sim.detect_doa(pos.x_val, pos.y_val)
                if detected:
                    self.doa_angles[drone] = doa

            # ── Reward shaping ──────────────────────────────────────────
            reward = 0.0
            # A. Progress: closer to survivor
            reward += (50.0 - dist_surv) * 0.1
            # B. Energy penalty: power ∝ speed²
            speed_val = math.hypot(vel.x_val, vel.y_val)
            reward -= 0.005 * (speed_val ** 2)
            # C. Altitude guardrail
            if pos.z_val > -2.0 or pos.z_val < -15.0:
                reward -= 5.0
            # D. Action smoothness penalty
            reward += self._step_rewards.get(drone, 0.0)

            # ── Visual confirmation (Stage 4) ────────────────────────────
            rescue_bonus = 0.0
            if dist_surv < 15.0:
                # Close enough — attempt visual confirmation
                # Force into AUDIO_LOCK if not already (proximity override)
                if self.search_states[drone] == 0.0:
                    self.search_states[drone] = 1.0
                    _, doa_est = self.audio_sim.detect_doa(pos.x_val, pos.y_val)
                    self.doa_angles[drone] = doa_est
                print(f"  [{drone}] Attempting visual confirm dist={dist_surv:.1f}m...")
                rescue_bonus = self._attempt_visual_confirmation(
                    drone, pos, dist_surv, infos
                )

            reward += rescue_bonus

            # E. Collision penalty
            if is_collision:
                reward -= 100.0
                print(f"  [{drone}] ❌ COLLISION!")

            rewards[drone] = reward
            done           = (self.current_step >= self.max_steps) or is_collision
            dones[drone]   = done

            if drone not in infos:
                infos[drone] = {}
            coverage_val = float(np.sum(self.coverage_map)) / (self.grid_size ** 2)
            infos[drone].update({
                "battery":  self.batteries[drone],
                "dist":     dist_surv,
                "coverage": coverage_val,
            })

        dones["__all__"] = any(dones[d] for d in self.drone_ids)

        # ── 4. Write live telemetry for dashboard ──────────────────────────
        self._write_telemetry(infos)

        return obs, rewards, dones, infos

    # ══════════════════════════════════════════════════════════════════════════
    # VISUAL CONFIRMATION — Stage 4 + Stage 5
    # ══════════════════════════════════════════════════════════════════════════
    def _attempt_visual_confirmation(self, drone, pos, dist_surv, infos) -> float:
        """
        Activate gimballed camera → DoA azimuth, capture frame, run YOLO.
        On confirmation: save rescue package, reroute swarm.
        Returns rescue bonus (float).
        """
        try:
            doa_angle = self.doa_angles[drone]

            # ── Gimbal: pitch -90° AND yaw to MUSIC DoA azimuth ─────────
            cam_quat = YoloDetector.compute_gimbal_quaternion(doa_angle)
            cam_pose = airsim.Pose(airsim.Vector3r(0, 0, 0), cam_quat)
            self.client.simSetCameraPose("0", cam_pose, vehicle_name=drone)

            # ── Capture frame ────────────────────────────────────────────
            responses = self.client.simGetImages(
                [airsim.ImageRequest("0", airsim.ImageType.Scene, False, False)],
                vehicle_name=drone,
            )

            if not responses:
                return 0.0

            image_response = responses[0]
            confirmed, conf = self.yolo.process_frame(
                image_response  = image_response,
                distance_to_target = dist_surv,
                doa_angle_rad   = doa_angle,
                camera_yaw_rad  = doa_angle,    # camera aligned to DoA
            )

            if confirmed:
                # ── Stage 5: Mission Complete ────────────────────────────
                # Find which victim we rescued
                rescued_idx = -1
                for idx, (vx, vy) in enumerate(self.victims):
                    if math.hypot(vx - pos.x_val, vy - pos.y_val) < 15.0:
                        rescued_idx = idx
                        break
                
                if rescued_idx != -1 and rescued_idx not in self.rescued_indices:
                    self.rescued_indices.append(rescued_idx)
                    v_id = f"Victim_{rescued_idx}"
                    print(f"  [{drone}] ✅ RESCUE CONFIRMED! Victim {rescued_idx} at ({vx:.1f}, {vy:.1f})")
                    
                    try:
                        self.client.simDestroyObject(v_id)
                    except: pass
                    
                    # Stop audio simulator from emitting sound from this victim
                    active_survs = [
                        v for i, v in enumerate(self.victims) 
                        if i not in self.rescued_indices
                    ]
                    self.audio_sim.set_survivor_positions(active_survs)
                
                # Save full rescue package to base station
                self.rescue_pm.save_package(
                    drone_id      = drone,
                    survivor_xy   = (vx, vy),
                    doa_angle_rad = doa_angle,
                    yolo_conf     = conf,
                    audio_snippet = self.audio_sim.get_audio_snippet(),
                    step          = self.current_step,
                    episode       = self.current_episode,
                    image_response= image_response,
                    yolo_detector = self.yolo,
                )

                infos[drone] = {"rescue": True, "yolo_conf": conf,
                                "survivor_xy": (vx, vy)}

                self.search_states[drone] = 0.0
                self.doa_angles[drone]    = 0.0

                # Release any drones that came to assist, return them to patrol
                for d in self.drone_ids:
                    if self.search_states[d] == 2.0:
                        self.search_states[d] = 0.0
                        print(f"  [{d}] Rescue complete — resuming patrol")

                return 200.0
            else:
                # BUG FIX #3: If visual confirmation fails, keep audio lock active
                # Allow retry on next step by staying in AUDIO_LOCK (1.0)
                print(f"  [{drone}] ❌ YOLO failed: confidence={conf:.3f} (need >{self.yolo.confidence_threshold}) at dist={dist_surv:.1f}m")
                if self.search_states[drone] == 1.0 and dist_surv < 28.0:
                    pass  # Stay in AUDIO_LOCK for next retry attempt
                return 0.0

        except Exception as exc:
            import traceback; traceback.print_exc()

        return 0.0

    def _compute_terrain_z(self, drone: str, current_z: float) -> float:
        """
        Returns a target Z coordinate (NED: negative = up) that strictly maintains 
        MIN_GROUND_CLEAR and prevents flying into mountains.
        """
        z_cmd = self.CRUISE_ALT
        if drone in self.sensors:
            clr = self.sensors[drone].distance.get_clearance()
            if clr < self.MIN_GROUND_CLEAR:
                # We need to raise altitude. Ground absolute Z is roughly (current_z + clr).
                # New target Z should be ground Z - MIN_GROUND_CLEAR - extra buffer.
                target_z = (current_z + clr) - self.MIN_GROUND_CLEAR - 4.0
                z_cmd = min(target_z, self.CRUISE_ALT)  # min means highest altitude
            else:
                # Safely high enough. If we're way above CRUISE_ALT, gently descend.
                z_cmd = min(self.CRUISE_ALT, current_z + 1.0)
        return z_cmd

    # ══════════════════════════════════════════════════════════════════════════
    # SWARM RE-ROUTING
    # ══════════════════════════════════════════════════════════════════════════
    def _reroute_nearby_drones(self, target_x: float, target_y: float,
                                exclude: str) -> None:
        """
        Steer the N_REROUTE_DRONES nearest patrol drones toward target.
        REROUTE_RADIUS is now full-map so all drones can be redirected.
        """
        candidates = []
        for d in self.drone_ids:
            if d == exclude:
                continue
            if self.search_states[d] in (1.0, 2.0):  # already engaged
                continue
            if self.delegated.get(d, False):
                continue
            if d in self.reroute_targets:             # already rerouted
                continue
            px, py, _ = self._positions.get(d, [0, 0, 0])
            dist = math.hypot(px - target_x, py - target_y)
            candidates.append((dist, d))

        candidates.sort(key=lambda x: x[0])
        rerouted = 0
        for _, d in candidates:
            if rerouted >= self.N_REROUTE_DRONES:
                break
            self.reroute_targets[d] = (target_x, target_y)
            print(f"[DisasterEnv] Re-routing {d} -> ({target_x:.1f}, {target_y:.1f})")
            rerouted += 1

    def _execute_audio_lock_nav(self, drone: str, pos: list) -> None:
        """
        AUDIO LOCK navigation: steer drone directly toward DoA bearing.
        Re-queries audio module for freshest DoA estimate each step.
        Also stays within boundary. Includes terrain/obstacle avoidance.
        """
        # Refresh DoA from audio module
        detected, fresh_doa = self.audio_sim.detect_doa(pos[0], pos[1])
        if detected:
            self.doa_angles[drone] = fresh_doa
        doa = self.doa_angles[drone]

        vx_cmd = self.APPROACH_SPEED * math.cos(doa)
        vy_cmd = self.APPROACH_SPEED * math.sin(doa)
        z_cmd  = self._compute_terrain_z(drone, pos[2])

        # ── LiDAR evasion ─────────────────────────────────────
        if drone in self.sensors:
            obs_lvl = self.sensors[drone].lidar.obstacle_level()
            if obs_lvl > 0:
                ev_x, ev_y = self.sensors[drone].lidar.evasion_vector()
                if obs_lvl == 2:  # DANGER
                    vx_cmd = ev_x * self.APPROACH_SPEED
                    vy_cmd = ev_y * self.APPROACH_SPEED
                elif obs_lvl == 1:  # WARNING
                    vx_cmd += ev_x * 3.0
                    vy_cmd += ev_y * 3.0

        # Boundary check: if flying out, override toward origin
        d_orig = math.hypot(pos[0], pos[1])
        if d_orig > self.PATROL_RADIUS:
            hb = math.atan2(-pos[1], -pos[0])
            vx_cmd = self.APPROACH_SPEED * math.cos(hb)
            vy_cmd = self.APPROACH_SPEED * math.sin(hb)
            doa    = hb

        self.movement_managers[drone].move_by_velocity_z_smooth(
            vx=vx_cmd, vy=vy_cmd, z=z_cmd, duration=0.10,
            yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=math.degrees(doa))
        )
        self.batteries[drone] -= (0.01 + 0.003 * min(self.APPROACH_SPEED * 2, 10.0))

    def _separation_velocity(self, drone: str, pos: list):
        """
        Compute repulsion velocity to keep drones separated by SEPARATION_DIST.
        Returns (sep_vx, sep_vy).
        """
        sep_vx, sep_vy = 0.0, 0.0
        for other in self.drone_ids:
            if other == drone:
                continue
            op   = self._positions.get(other, [0.0, 0.0, 0.0])
            dist = math.hypot(pos[0] - op[0], pos[1] - op[1])
            if 0.5 < dist < self.SEPARATION_DIST:
                strength = (self.SEPARATION_DIST - dist) / self.SEPARATION_DIST * 4.0
                sep_vx  += (pos[0] - op[0]) / dist * strength
                sep_vy  += (pos[1] - op[1]) / dist * strength
        return sep_vx, sep_vy

    def _execute_reroute(self, drone: str) -> None:
        """
        Directly steer a re-routed drone toward its target.
        Clears reroute_target once within 4m.
        """
        tx, ty = self.reroute_targets[drone]
        px, py, _ = self._positions.get(drone, [0, 0, 0])
        dist = math.hypot(px - tx, py - ty)
        if dist < 4.0:
            del self.reroute_targets[drone]
            return

        heading = math.atan2(ty - py, tx - px)
        speed   = min(self.APPROACH_SPEED, dist)
        vx_cmd  = speed * math.cos(heading)
        vy_cmd  = speed * math.sin(heading)
        z_cmd   = self._compute_terrain_z(drone, px) # px here is misleading, but we have py, pz. Wait, we need pos array.
        px, py, pz = self._positions.get(drone, [0, 0, 0])
        z_cmd   = self._compute_terrain_z(drone, pz)

        # ── LiDAR evasion in reroute ──────────────────────────
        if drone in self.sensors:
            obs_lvl = self.sensors[drone].lidar.obstacle_level()
            if obs_lvl > 0:
                ev_x, ev_y = self.sensors[drone].lidar.evasion_vector()
                if obs_lvl == 2:
                    vx_cmd = ev_x * self.APPROACH_SPEED
                    vy_cmd = ev_y * self.APPROACH_SPEED
                elif obs_lvl == 1:
                    vx_cmd += ev_x * 3.0
                    vy_cmd += ev_y * 3.0

        # Add separation even during reroute
        sx, sy = self._separation_velocity(drone, [px, py, 0])
        vx_cmd += sx
        vy_cmd += sy

        self.movement_managers[drone].move_by_velocity_z_smooth(
            vx=vx_cmd, vy=vy_cmd, z=z_cmd, duration=0.10,
            yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=math.degrees(heading))
        )
        self.batteries[drone] -= (0.01 + 0.003 * min(speed * 2, 10.0))

    # ══════════════════════════════════════════════════════════════════════════
    # ENERGY DELEGATION
    # ══════════════════════════════════════════════════════════════════════════
    def _check_battery_delegation(self) -> None:
        """
        PDF Stage 3 — Energy Awareness:
        "Battery state is continuously monitored; the nearest available drone
        may be delegated if battery is low."

        When a drone's battery drops below BATTERY_DELEGATE (20%):
          1. Command the drone to hover (stop draining energy on movement)
          2. Find the nearest healthy drone (battery > BATTERY_HEALTHY)
          3. Steer the healthy drone to assist (add to reroute_targets)
        """
        for drone in self.drone_ids:
            if self.batteries[drone] > self.BATTERY_DELEGATE:
                continue
            if self.delegated.get(drone, False):
                continue

            print(f"[DisasterEnv] ⚡ {drone} battery critical ({self.batteries[drone]:.1f}%) — hovering")
            self.delegated[drone] = True

            # Hover in place to conserve remaining battery
            try:
                self.client.hoverAsync(vehicle_name=drone)
            except Exception:
                pass

            # Find nearest healthy delegate
            px, py, _ = self._positions.get(drone, [0, 0, 0])
            best_d, best_dist = None, float("inf")
            for other in self.drone_ids:
                if other == drone or self.delegated.get(other, False):
                    continue
                if self.batteries[other] < self.BATTERY_HEALTHY:
                    continue
                ox, oy, _ = self._positions.get(other, [0, 0, 0])
                d = math.hypot(ox - px, oy - py)
                if d < best_dist:
                    best_dist, best_d = d, other

            if best_d and best_d not in self.reroute_targets:
                self.reroute_targets[best_d] = (px, py)
                print(f"[DisasterEnv] 🔁 Delegating {drone}→{best_d} (dist {best_dist:.1f}m)")

    # ══════════════════════════════════════════════════════════════════════════
    # OBSERVATION
    # ══════════════════════════════════════════════════════════════════════════
    def _get_obs(self) -> dict:
        obs_dict      = {}
        all_positions = {}
        cached_states = {}

        for drone in self.drone_ids:
            try:
                s   = self.client.getMultirotorState(vehicle_name=drone)
                cached_states[drone] = s
                pos = s.kinematics_estimated.position
                all_positions[drone] = [pos.x_val, pos.y_val, pos.z_val]
                self._positions[drone] = [pos.x_val, pos.y_val, pos.z_val]
            except Exception:
                all_positions[drone]   = [0.0, 0.0, 0.0]
                self._positions[drone] = [0.0, 0.0, 0.0]

        for drone in self.drone_ids:
            s = cached_states.get(drone)
            if not s:
                continue
            pos = s.kinematics_estimated.position
            vel = s.kinematics_estimated.linear_velocity
            lidar = self._get_lidar_data(drone)

            ego = [
                pos.x_val, pos.y_val, pos.z_val,
                vel.x_val, vel.y_val, vel.z_val,
                self.batteries[drone],
                self.search_states[drone],
                self.doa_angles[drone],
                lidar[0], lidar[1], lidar[2],   # LiDAR: left, center, right
            ]

            nbr_pos = []
            # BUG FIX #4: Sort neighbors by drone ID for consistent ordering
            # This ensures the GNN sees the same neighbor arrangement regardless of which drone observes
            other_drones = sorted([d for d in self.drone_ids if d != drone])
            for other in other_drones:
                nbr_pos.extend(all_positions[other])

            obs_dict[drone] = np.array(ego + nbr_pos, dtype=np.float32)

        return obs_dict

    # ══════════════════════════════════════════════════════════════════════════
    # LIDAR
    # ══════════════════════════════════════════════════════════════════════════
    def _get_lidar_data(self, drone: str):
        """3-zone LiDAR: left / center / right (normalised 0–1, 1=clear)."""
        try:
            raw = self.client.getLidarData(lidar_name="LidarSensor1", vehicle_name=drone)
            if not raw or len(raw.point_cloud) < 3:
                return [1.0, 1.0, 1.0]
            pts     = np.array(raw.point_cloud).reshape(-1, 3)
            dists   = np.linalg.norm(pts[:, :2], axis=1)
            angles  = np.arctan2(pts[:, 1], pts[:, 0])
            left    = np.min(dists[(angles > 0.5) & (angles <= 3.14)])   if any((angles > 0.5) & (angles <= 3.14))    else 20.0
            center  = np.min(dists[(angles >= -0.5) & (angles <= 0.5)]) if any((angles >= -0.5) & (angles <= 0.5))  else 20.0
            right   = np.min(dists[(angles < -0.5) & (angles >= -3.14)]) if any((angles < -0.5) & (angles >= -3.14)) else 20.0
            return [min(left/20.0, 1.0), min(center/20.0, 1.0), min(right/20.0, 1.0)]
        except Exception:
            return [1.0, 1.0, 1.0]

    # ══════════════════════════════════════════════════════════════════════════
    # COVERAGE MAP
    # ══════════════════════════════════════════════════════════════════════════
    def _update_coverage_map(self, x: float, y: float) -> None:
        gx = int((x / self.cell_size) + self.grid_size / 2)
        gy = int((y / self.cell_size) + self.grid_size / 2)
        for ix in range(max(0, gx - 2), min(self.grid_size, gx + 3)):
            for iy in range(max(0, gy - 2), min(self.grid_size, gy + 3)):
                self.coverage_map[ix, iy] = 1.0

    # ══════════════════════════════════════════════════════════════════════════
    # DASHBOARD TELEMETRY
    # ══════════════════════════════════════════════════════════════════════════
    def _write_telemetry(self, infos: dict) -> None:
        """
        Write a live telemetry snapshot to dashboard/telemetry.json.
        The dashboard polls this file every 500 ms for real-time updates.
        Includes GNN-relevant debugging information.
        """
        try:
            coverage_val = float(np.sum(self.coverage_map)) / (self.grid_size ** 2)
            
            # Use middle of active victims list as anchor
            active_victims = [v for i, v in enumerate(self.victims) if i not in self.rescued_indices]
            if active_victims:
                sx, sy = active_victims[0]
            else:
                sx, sy = 0, 0

            drones_data = {}
            
            # Build GNN-relevant debug info
            debug_gnn = {
                "audio_locks": [],  # Drones in AUDIO_LOCK state
                "potential_edges": [],  # Potential GNN edges (drones within range)
                "reroute_active": list(self.reroute_targets.keys()),
                "delegated_count": sum(1 for d in self.delegated.values() if d),
            }
            
            for drone in self.drone_ids:
                px, py, pz = self._positions.get(drone, [0, 0, 0])
                state_label = {
                    0.0: "PATROL",
                    1.0: "AUDIO_LOCK",
                    2.0: "VISUAL_CONFIRM",
                }.get(self.search_states[drone], "UNKNOWN")
                
                # Track audio locks for GNN
                if self.search_states[drone] == 1.0:
                    debug_gnn["audio_locks"].append(drone)

                drones_data[drone] = {
                    "pos":          [round(px, 2), round(py, 2), round(pz, 2)],
                    "battery":      round(self.batteries[drone], 1),
                    "state":        state_label,
                    "doa_deg":      round(math.degrees(self.doa_angles[drone]), 1),
                    "delegated":    self.delegated.get(drone, False),
                    "rerouting":    drone in self.reroute_targets,
                    "dist_to_surv": round(math.hypot(px - sx, py - sy), 1),
                }
            
            # Build potential GNN edges (drones within communication range)
            # For visualization on dashboard
            comm_range = 300.0  # Must match UnifiedGNNPPOAgent
            for i, d1 in enumerate(self.drone_ids):
                for d2 in self.drone_ids[i+1:]:
                    p1 = self._positions.get(d1, [0, 0, 0])
                    p2 = self._positions.get(d2, [0, 0, 0])
                    dist = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
                    if dist < comm_range:
                        signal_strength = round(1.0 - (dist / comm_range), 2)
                        debug_gnn["potential_edges"].append({
                            "from": d1,
                            "to": d2,
                            "distance_m": round(dist, 1),
                            "signal_strength": signal_strength
                        })

            rescue_stats = self.rescue_pm.get_summary_stats()
            audio_data   = self.audio_sim.get_telemetry()

            telemetry = {
                "timestamp":     datetime.now(timezone.utc).isoformat(),
                "episode":       self.current_episode,
                "step":          self.current_step,
                "max_steps":     self.max_steps,
                "coverage_pct":  round(coverage_val * 100, 1),
                "survivor_pos":  [round(sx, 2), round(sy, 2)],
                "curriculum_m":  self.goal_distance_limit,
                "drones":        drones_data,
                "audio":         audio_data,
                "rescue_stats":  rescue_stats,
                "gnn_debug":     debug_gnn,  # GNN visualization data
            }

            with open(_TELEMETRY_PATH, "w") as f:
                json.dump(telemetry, f, indent=2)

        except Exception as e:
            pass  # Never crash training due to telemetry write failure


# ── Smoke test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    env = DisasterEnv()
    obs = env.reset()
    for k, v in obs.items():
        print(f"Obs {k}: shape={v.shape}  dtype={v.dtype}")

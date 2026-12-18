"""
fast_env.py — headless kinematic twin of ``DisasterEnv`` (no AirSim)
====================================================================

Same mission logic as :mod:`swarmsar.env.disaster_env` — star-sweep patrol,
audio lock → reroute of the 2 nearest free drones → camera confirmation,
battery delegation, collision recovery, 2 m coverage grid, victims in a
20–120 m ring — but the drones are point masses with a first-order velocity
response, so an episode runs in about a second instead of minutes.

Differences from ``DisasterEnv`` (all deliberate, all documented):

* **Physics.** Point-mass drones at the cruise altitude, velocity tracks the
  command with time constant ``vel_tau`` and an acceleration limit. No terrain,
  trees or LiDAR (LiDAR zones read 1.0, as in ``DisasterEnv`` without a LiDAR).
  Collisions are drone–drone only (centres closer than ``collision_dist``).
* **Time.** One step = ``dt`` sim-seconds (0.2 s ≈ the AirSim control period
  with 5 drones on the laptop). All times in the metrics are sim-seconds.
* **Sensors.** The audio chain is the WP-0 ``AudioSimulator`` model (same
  equations, same constants) and the camera confirmation is the WP-0
  ``YoloDetector`` decision rule (confirmed iff 2-D distance ≤ 10 m with the
  gimbal on the DoA), re-implemented here so they draw from the env's seeded
  RNG — the originals use the global NumPy RNG and are not reproducible.
* **Energy (new).** Linear power model ``P = P_hover + k_v·|v| + P_payload``
  integrated every step; battery % = state of charge of a ``capacity_wh`` pack.
  Drones start at a random state of charge (``initial_soc``) — a search already
  in progress — so the 20 % delegation threshold is actually reached inside a
  300 s episode. A drone at 0 % is lost (lands, stops sensing).
* **Comms (new).** Every inter-drone message goes through a Bernoulli
  packet-loss channel (loss probability ``packet_loss``, range ``comm_range``):
  neighbour positions in the observation (stale when lost), coverage-map
  gossip, reroute broadcasts and delegation hand-overs (retried until
  delivered). ``comms: false`` removes all inter-drone messages (ablation).
* **Action modes.** ``action_mode: residual`` is exactly ``DisasterEnv``: the
  scripted star sweep plus up to ±3 m/s from the action. ``action_mode:
  direct`` lets the action set the patrol velocity (``a·MAX_SPEED``); this is
  the mode the learned policies and the baselines use (WP-4: "the policy
  really controls navigation"). Rescue interrupt, reroute and delegation stay
  scripted in both modes, as in the paper.
* **Reward.** ``reward: paper`` = coverage gain (new cells this drone saw)
  − speed² + rescue bonus − collision penalty. ``reward: legacy`` is the
  ``DisasterEnv`` shaping (it uses the ground-truth victim distance, so it is
  not used for training).
* **Extra observation features** (``obs_extras: true``, appended after the
  DisasterEnv layout): time remaining, fraction of victims rescued, and the
  unseen fraction of the drone's *own* coverage knowledge (own footprint plus
  maps gossiped over comms) in 8 bearing sectors, at short (≤ 50 m) and long
  range. Everything is derivable on board; no ground truth.

Observation per drone (``24`` for 5 drones without extras):
  Ego  [0:12]: x, y, z, vx, vy, vz, battery, search_state, doa_angle, lidar×3
  Nbr        : (N−1) × (x, y, z) of the other drones (last received), by ID
  Extras     : [time_left, rescued_frac, near_unseen×8, far_unseen×8] (optional)
Action (3,) per drone: [vx, vy, yaw_rate] ∈ [-1, 1]
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from enum import IntEnum

from swarmsar.env.received import HANDOVER_TIMEOUT, HELPER_MAX_AGE, ReceivedTable


class SearchState(IntEnum):
    """Same values as disaster_env.SearchState (not imported: that pulls in AirSim)."""

    PATROL = 0
    AUDIO_LOCK = 1
    VISUAL_CONFIRM = 2

# ── WP-0 audio model constants (copied from perception/audio/simulator.py) ────
_VAD_SNR_DB = 3.0
_VAD_ENERGY = 1e-4
_GHDSS_MEAN_DB = 12.0
_GHDSS_STD_DB = 1.5
_NOMINAL_PROP = 0.5 + (0.15 + 0.08 + 0.05) * math.sqrt(2.0 / math.pi)
_NOMINAL_RESIDUAL = _NOMINAL_PROP * 10 ** (-_GHDSS_MEAN_DB / 10.0)
_DETECT_CONFIRM_DIST = 10.0   # YoloDetector: base_conf 0.85 at ≤ 10 m ≥ threshold 0.85


@dataclass
class EnergyConfig:
    hover_w: float = 180.0           # W, hover power of a ~1.5 kg quad
    speed_w_per_ms: float = 6.0      # W per m/s of horizontal speed (linear term)
    payload_w: float = 20.0          # W, camera + mics + compute
    capacity_wh: float = 74.0        # Wh, 4S 5000 mAh LiPo
    initial_soc: Tuple[float, float] = (0.35, 1.0)


@dataclass
class RewardConfig:
    mode: str = "paper"              # paper | legacy
    coverage: float = 0.5            # per newly seen 2 m cell
    speed2: float = 0.005            # per (m/s)²
    rescue: float = 200.0
    collision: float = 100.0
    # mode "time" (configs/RETRAIN_PROTOCOL.md section 3; ground truth, training only)
    w_time: float = 1.0
    w_rescue: float = 10.0
    w_collision: float = 5.0
    w_coverage: float = 0.0


@dataclass
class FastEnvConfig:
    n_drones: int = 5
    n_victims: int = 3
    dt: float = 0.2
    max_steps: int = 1500
    action_mode: str = "direct"      # direct | residual
    obs_extras: bool = True
    comms: bool = True
    packet_loss: float = 0.1
    comm_range: float = 300.0
    end_on_all_rescued: bool = True
    acoustic_radius: float = 60.0
    doa_noise_deg: float = 5.0
    vel_tau: float = 0.4             # s, velocity response time constant
    max_accel: float = 8.0           # m/s²
    collision_dist: float = 2.0      # m, drone–drone contact
    victim_radius: Tuple[float, float] = (20.0, 120.0)   # m, victims spawn in this ring
    # radius: r ~ U(r_min, r_max) as DisasterEnv (denser near the centre per m²);
    # area: uniform over the ring's area (robustness check)
    victim_sampling: str = "radius"
    # Disaster scenario (configs/scenarios.yaml). "clear" with sensor_model "auto" is the
    # original WP-0 sensor model, bit-for-bit. Any other scenario (or sensor_model
    # "measured") uses curves fitted from Unreal/audio measurements
    # (configs/scenario_sensor_models.yaml) and refuses to run without them.
    scenario: str = "clear"
    sensor_model: str = "auto"       # auto | legacy | measured
    scenarios_file: Optional[str] = None
    sensor_models_file: Optional[str] = None
    # Information model (configs/RETRAIN_PROTOCOL.md). "legacy" is bit-for-bit the first mode.
    info_model: str = "legacy"       # legacy | received
    policy_comms: bool = True        # received only: False hides received content from the policy
    scripted_help: bool = True       # received only: False disables helper reroutes and hand-overs
    energy: EnergyConfig = field(default_factory=EnergyConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "FastEnvConfig":
        d = dict(d or {})
        energy = EnergyConfig(**d.pop("energy", {}) or {})
        if isinstance(energy.initial_soc, list):
            energy.initial_soc = tuple(energy.initial_soc)
        reward = RewardConfig(**d.pop("reward", {}) or {})
        if "victim_radius" in d:
            d["victim_radius"] = tuple(d["victim_radius"])
        return cls(energy=energy, reward=reward, **d)


# ══════════════════════════════════════════════════════════════════════════════
class FastEnv:
    """Headless N-drone twin of DisasterEnv. Same reset()/step() API."""

    # Mission constants: identical to DisasterEnv
    CRUISE_ALT = -25.0
    ALT_TOLERANCE = 10.0
    MAX_SPEED = 15.0
    MAX_YAW = 45.0
    APPROACH_SPEED = 10.0
    PATROL_SPEED = 12.0
    PATROL_RADIUS = 140.0
    PATROL_INNER_RADIUS = 15.0
    SEPARATION_DIST = 14.0
    BATTERY_DELEGATE = 20.0
    BATTERY_HEALTHY = 40.0
    N_REROUTE_DRONES = 2
    RECOVERY_STEPS = 15
    CONFIRM_RANGE = 15.0
    LOCK_TIMEOUT = 30
    REROUTE_ARRIVE = 4.0
    REROUTE_RELEASE = 25.0
    VICTIM_RADIUS = (20.0, 120.0)
    START_RADIUS = 10.0
    GRID = 150
    CELL = 2.0
    N_EXTRAS = 18

    def __init__(self, config: Optional[FastEnvConfig | dict] = None, seed: Optional[int] = None):
        if not isinstance(config, FastEnvConfig):
            config = FastEnvConfig.from_dict(config)
        self.cfg = config
        self.n = int(config.n_drones)
        self.drone_ids = [f"Drone{i + 1}" for i in range(self.n)]
        self.max_steps = int(config.max_steps)
        self.grid_size = self.GRID
        self.cell_size = self.CELL
        self.rng = np.random.default_rng(seed)
        n = self.n
        self.sectors_deg = np.array([360.0 * i / n for i in range(n)])
        r0 = self.START_RADIUS if n <= 5 else max(self.START_RADIUS, 0.5 * self.SEPARATION_DIST / math.sin(math.pi / n))
        self.start_xy = np.stack([r0 * np.cos(np.radians(self.sectors_deg)),
                                  r0 * np.sin(np.radians(self.sectors_deg))], axis=1)
        self.source_level = 10 ** (_VAD_SNR_DB / 10.0) * _NOMINAL_RESIDUAL * config.acoustic_radius ** 2
        self._build_sector_tables()
        if config.info_model not in ("legacy", "received"):
            raise ValueError(f"info_model must be legacy or received, not {config.info_model!r}")
        if config.info_model == "legacy" and not (config.policy_comms and config.scripted_help):
            raise ValueError("policy_comms / scripted_help are only defined for info_model 'received'")
        self.recv = config.info_model == "received"
        self.scn = None
        if config.sensor_model not in ("auto", "legacy", "measured"):
            raise ValueError(f"sensor_model must be auto, legacy or measured, not {config.sensor_model!r}")
        if config.sensor_model == "measured" or (config.sensor_model == "auto" and config.scenario != "clear"):
            from swarmsar.env.scenarios import load_model
            self.scn = load_model(config.scenario, config.scenarios_file, config.sensor_models_file)
        elif config.scenario != "clear":
            raise ValueError("sensor_model 'legacy' is only defined for scenario 'clear'")
        self.current_episode = 0
        self.current_step = 0
        self.victims: List[Tuple[float, float]] = []
        self.rescued_indices: List[int] = []

    # ── Pre-computed geometry for the coverage-sector features ────────────────
    def _build_sector_tables(self) -> None:
        rw = 25  # cells = 50 m
        dx, dy = np.meshgrid(np.arange(-rw, rw + 1), np.arange(-rw, rw + 1), indexing="ij")
        inside = (dx ** 2 + dy ** 2 <= rw ** 2) & ((dx != 0) | (dy != 0))
        self._near_dx, self._near_dy = dx[inside], dy[inside]
        sec = ((np.arctan2(self._near_dy, self._near_dx) + np.pi) / (2 * np.pi) * 8).astype(int) % 8
        self._near_sec = sec
        self._near_count = np.bincount(sec, minlength=8).astype(np.float64)
        # Long range: 15 × 15 blocks of 10 × 10 cells (20 m)
        b = np.arange(15) * 20.0 - 150.0 + 10.0
        bx, by = np.meshgrid(b, b, indexing="ij")
        self._block_xy = np.stack([bx.ravel(), by.ravel()], axis=1)
        self._block_in = np.hypot(bx.ravel(), by.ravel()) <= self.PATROL_RADIUS + 5.0
        cx = (np.arange(self.GRID) + 0.5) * self.CELL - self.GRID * self.CELL / 2
        gx, gy = np.meshgrid(cx, cx, indexing="ij")
        self.cell_xy = np.stack([gx, gy], axis=-1)              # [G, G, 2] cell centres
        self.cell_in_disk = np.hypot(gx, gy) <= self.PATROL_RADIUS

    # ══════════════════════════════════════════════════════════════════════════
    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        n, cfg = self.n, self.cfg
        self.current_step = 0
        self.pos = np.zeros((n, 3))
        self.pos[:, :2] = self.start_xy
        self.pos[:, 2] = self.CRUISE_ALT
        self.vel = np.zeros((n, 3))
        self.cmd = np.zeros((n, 2))
        lo, hi = cfg.energy.initial_soc
        self.batteries = self.rng.uniform(lo, hi, size=n) * 100.0
        self.energy_wh = np.zeros(n)
        self.alive = np.ones(n, dtype=bool)
        self.search_states = np.full(n, int(SearchState.PATROL))
        self.doa = np.zeros(n)
        self.range_est = np.full(n, np.inf)
        self.lock_silence = np.zeros(n, dtype=int)
        self.reroute: Dict[int, Tuple[float, float]] = {}
        self.delegated = np.zeros(n, dtype=bool)
        self.pending_delegation: Dict[int, None] = {}
        self.recovering = np.zeros(n, dtype=int)
        self.patrol_hdg = np.radians(self.sectors_deg + self.rng.uniform(-15.0, 15.0, size=n))
        self.patrol_r = np.full(n, 10.0)
        self.patrol_dir = np.ones(n, dtype=int)
        self.collision_count = np.zeros(n, dtype=int)
        self.delegation_events = 0
        self.coverage_map = np.zeros((self.GRID, self.GRID), dtype=bool)
        self.known = np.zeros((n, self.GRID, self.GRID), dtype=bool)
        self.nbr_pos = np.zeros((n, n, 3))            # last received position of j at i
        self.nbr_known = np.eye(n, dtype=bool)
        self.delivered = np.eye(n, dtype=bool)
        r_min, r_max = cfg.victim_radius
        if cfg.victim_sampling == "area":
            dist = np.sqrt(self.rng.uniform(r_min ** 2, r_max ** 2, size=cfg.n_victims))
        else:
            dist = self.rng.uniform(r_min, r_max, size=cfg.n_victims)
        ang = self.rng.uniform(0, 2 * math.pi, size=cfg.n_victims)
        self.victims = [(float(d * math.cos(a)), float(d * math.sin(a))) for d, a in zip(dist, ang, strict=True)]
        self.rescued_indices = []
        self.first_vad_time = [math.nan] * cfg.n_victims
        self.rescue_time = [math.nan] * cfg.n_victims
        self.rescue_log: List[dict] = []
        self.occlusion = np.zeros(cfg.n_victims)
        self.hot_spots: List[Tuple[float, float]] = []
        self.blob: Dict[int, Tuple[int, Tuple[float, float]]] = {}
        self.blob_near = np.zeros(n, dtype=int)
        self.false_alarm_diversions = 0
        self.false_alarm_steps = 0
        if self.scn is not None:
            self._generate_scenario_world()
        if self.recv:
            self.tab = ReceivedTable(n, cfg.n_victims)
            self.own_known = np.zeros_like(self.known)
            self.event_est = np.zeros((cfg.n_victims, 2))    # reported position of each rescue event
            self.accepted_from = np.full(n, -1)
            self._handover: Dict[int, dict] = {}
        self._comms_exchange()
        for i in range(n):
            self._mark_coverage(i)
        return self._get_obs()

    # ── Properties mirroring DisasterEnv ──────────────────────────────────────
    @property
    def positions(self) -> Dict[str, List[float]]:
        return {d: self.pos[i].tolist() for i, d in enumerate(self.drone_ids)}

    def coverage_fraction(self) -> float:
        return float(self.coverage_map.mean())

    def set_curriculum(self, episode: int) -> None:
        self.current_episode = episode

    def close(self) -> None:
        pass

    @property
    def sim_time(self) -> float:
        return self.current_step * self.cfg.dt

    # ══════════════════════════════════════════════════════════════════════════
    def step(self, action_dict):
        """action_dict: {drone_id: action(3,)} or an array [N, 3]."""
        n, cfg = self.n, self.cfg
        if isinstance(action_dict, dict):
            act = np.zeros((n, 3))
            for i, d in enumerate(self.drone_ids):
                if d in action_dict:
                    act[i] = np.asarray(action_dict[d], dtype=np.float64)[:3]
        else:
            act = np.asarray(action_dict, dtype=np.float64).reshape(n, 3)
        act = np.clip(act, -1.0, 1.0)

        self._check_battery_delegation()

        cmd = np.zeros((n, 2))
        for i in range(n):
            if not self.alive[i] or self.delegated[i]:
                continue   # hovering (delegated) or landed
            if self.recovering[i] > 0:
                self.recovering[i] -= 1
                continue
            if i in self.reroute:
                cmd[i] = self._reroute_cmd(i)
            elif self.search_states[i] != SearchState.PATROL:
                cmd[i] = self._audio_lock_cmd(i)
            else:
                cmd[i] = self._patrol_cmd(i, act[i])
        self.cmd = cmd
        self._integrate(cmd)

        self.current_step += 1
        self._comms_exchange()
        if self.scn is not None and self.cfg.comms:
            self.rejected = np.stack([self.rejected[self.delivered[i]].any(axis=0) for i in range(n)])

        rewards = np.zeros(n)
        collided = self._collisions()
        time_mode = cfg.reward.mode == "time"
        if time_mode:
            split_cells = self._split_new_cells()
            rescued_before = len(self.rescued_indices)
        infos: Dict[str, dict] = {}
        for i, d in enumerate(self.drone_ids):
            info = infos.setdefault(d, {})
            new_cells = self._mark_coverage(i) if self.alive[i] else 0
            if collided[i]:
                self._handle_collision(i)
            self._update_audio(i)

            r = 0.0
            if cfg.reward.mode == "legacy":
                dist_surv = self._nearest_victim_dist(i)
                if math.isfinite(dist_surv):
                    r += (50.0 - dist_surv) * 0.1
                r -= 0.005 * float(self.vel[i, 0] ** 2 + self.vel[i, 1] ** 2)
            elif not time_mode:
                r += cfg.reward.coverage * new_cells
                r -= cfg.reward.speed2 * float(self.vel[i, 0] ** 2 + self.vel[i, 1] ** 2)

            if (self.search_states[i] != SearchState.PATROL and self.range_est[i] < self.CONFIRM_RANGE):
                self.search_states[i] = int(SearchState.VISUAL_CONFIRM)
                r += self._attempt_visual_confirmation(i, info)
            if collided[i]:
                r -= cfg.reward.collision
            rewards[i] = r
            info.update({"battery": float(self.batteries[i]), "coverage": self.coverage_fraction(),
                         "collision": bool(collided[i]), "state": int(self.search_states[i]),
                         "new_cells": int(new_cells)})

        if time_mode:
            rw, nv = cfg.reward, max(1, len(self.victims))
            gain = len(self.rescued_indices) - rescued_before
            left = len(self.victims) - len(self.rescued_indices)
            rewards = (-rw.w_time * cfg.dt * left / nv + rw.w_rescue * gain / nv
                       - rw.w_collision * collided + rw.w_coverage * split_cells)
        time_up = self.current_step >= self.max_steps
        all_rescued = len(self.rescued_indices) == len(self.victims)
        done_all = time_up or (cfg.end_on_all_rescued and all_rescued) or not self.alive.any()
        obs = self._get_obs()
        rew = {d: float(rewards[i]) for i, d in enumerate(self.drone_ids)}
        dones = {d: done_all for d in self.drone_ids}
        dones["__all__"] = done_all
        return obs, rew, dones, infos

    # ── Physics ───────────────────────────────────────────────────────────────
    def _integrate(self, cmd: np.ndarray) -> None:
        dt, cfg = self.cfg.dt, self.cfg
        v = self.vel[:, :2]
        dv = (cmd - v) * min(1.0, dt / cfg.vel_tau)
        dvn = np.linalg.norm(dv, axis=1, keepdims=True)
        lim = cfg.max_accel * dt
        dv = np.where(dvn > lim, dv / np.maximum(dvn, 1e-9) * lim, dv)
        v = v + dv
        v[~self.alive] = 0.0
        self.vel[:, :2] = v
        self.vel[:, 2] = 0.0
        self.pos[:, :2] += v * dt
        # Energy: linear model, every live drone pays hover + payload, plus the speed term
        e = cfg.energy
        speed = np.linalg.norm(v, axis=1)
        power = (e.hover_w + e.payload_w + e.speed_w_per_ms * speed) * self.alive
        wh = power * dt / 3600.0
        self.energy_wh += wh
        self.batteries -= wh / e.capacity_wh * 100.0
        dead = self.alive & (self.batteries <= 0.0)
        if dead.any():
            self.batteries[dead] = 0.0
            self.alive[dead] = False
            self.vel[dead] = 0.0
            for i in np.flatnonzero(dead):
                self.reroute.pop(int(i), None)
                self.blob.pop(int(i), None)
                self.search_states[i] = int(SearchState.PATROL)

    def _clamp(self, v: np.ndarray) -> np.ndarray:
        s = float(np.hypot(v[0], v[1]))
        return v / s * self.MAX_SPEED if s > self.MAX_SPEED else v

    def _separation(self, i: int) -> np.ndarray:
        d = self.pos[i, :2] - self.pos[:, :2]
        dist = np.hypot(d[:, 0], d[:, 1])
        m = (dist > 0.5) & (dist < self.SEPARATION_DIST) & self.alive
        m[i] = False
        if not m.any():
            return np.zeros(2)
        strength = (self.SEPARATION_DIST - dist[m]) / self.SEPARATION_DIST * 4.0
        return (d[m] / dist[m, None] * strength[:, None]).sum(axis=0)

    def _patrol_cmd(self, i: int, a: np.ndarray) -> np.ndarray:
        px, py = self.pos[i, 0], self.pos[i, 1]
        if self.cfg.action_mode == "residual":
            # Scripted star sweep (identical to DisasterEnv._execute_patrol)
            self.patrol_r[i] += self.patrol_dir[i] * (self.PATROL_SPEED * 0.1)
            if self.patrol_dir[i] == 1 and self.patrol_r[i] >= self.PATROL_RADIUS:
                self.patrol_dir[i] = -1
                self.patrol_hdg[i] += math.radians(15.0)
            elif self.patrol_dir[i] == -1 and self.patrol_r[i] <= self.PATROL_INNER_RADIUS:
                self.patrol_dir[i] = 1
                self.patrol_hdg[i] += math.radians(15.0)
            tx = self.patrol_r[i] * math.cos(self.patrol_hdg[i])
            ty = self.patrol_r[i] * math.sin(self.patrol_hdg[i])
            dx, dy = tx - px, ty - py
            dd = math.hypot(dx, dy)
            v = np.array([dx / dd, dy / dd]) * self.PATROL_SPEED if dd > 1.0 else np.zeros(2)
            v = v + a[:2] * 3.0
        else:
            v = a[:2] * self.MAX_SPEED
        d_orig = math.hypot(px, py)
        if d_orig > self.PATROL_RADIUS:
            hb = math.atan2(-py, -px)
            corr = min(1.0, (d_orig - self.PATROL_RADIUS) / 20.0)
            v = v * (1 - corr) + self.PATROL_SPEED * np.array([math.cos(hb), math.sin(hb)]) * corr
        return self._clamp(v + self._separation(i))

    def _audio_lock_cmd(self, i: int) -> np.ndarray:
        doa = self.doa[i]
        speed = self.APPROACH_SPEED
        if self.search_states[i] == SearchState.VISUAL_CONFIRM:
            speed = min(self.APPROACH_SPEED, max(2.0, self.range_est[i]))
        v = speed * np.array([math.cos(doa), math.sin(doa)])
        px, py = self.pos[i, 0], self.pos[i, 1]
        if math.hypot(px, py) > self.PATROL_RADIUS:
            h = math.atan2(-py, -px)
            v = self.APPROACH_SPEED * np.array([math.cos(h), math.sin(h)])
        return v

    def _reroute_cmd(self, i: int) -> np.ndarray:
        tx, ty = self.reroute[i]
        px, py = self.pos[i, 0], self.pos[i, 1]
        dist = math.hypot(px - tx, py - ty)
        if dist < self.REROUTE_ARRIVE:
            del self.reroute[i]
            return np.zeros(2)
        h = math.atan2(ty - py, tx - px)
        speed = min(self.APPROACH_SPEED, dist)
        v = speed * np.array([math.cos(h), math.sin(h)])
        return self._clamp(v + self._separation(i))

    # ── Comms channel ─────────────────────────────────────────────────────────
    def _link_ok(self) -> np.ndarray:
        """delivered[i, j]: drone i received drone j's packet this step."""
        n, cfg = self.n, self.cfg
        if not cfg.comms:
            return np.eye(n, dtype=bool)
        ok = self.rng.random((n, n)) >= cfg.packet_loss
        d = self.pos[:, None, :2] - self.pos[None, :, :2]
        ok &= np.hypot(d[..., 0], d[..., 1]) <= cfg.comm_range
        ok &= self.alive[None, :] & self.alive[:, None]
        np.fill_diagonal(ok, True)
        return ok

    def _send(self, i: int, j: int) -> bool:
        """One extra message i → j (reroute broadcast, delegation hand-over)."""
        if i == j:
            return True
        if not self.cfg.comms or not self.alive[j]:
            return False
        if math.hypot(*(self.pos[i, :2] - self.pos[j, :2])) > self.cfg.comm_range:
            return False
        return bool(self.rng.random() >= self.cfg.packet_loss)

    def _comms_exchange(self) -> None:
        ok = self._link_ok()
        self.delivered = ok
        for i in range(self.n):
            src = np.flatnonzero(ok[i])
            self.nbr_pos[i, src] = self.pos[src]
            self.nbr_known[i, src] = True
        if self.cfg.comms:
            # Coverage-map gossip: each drone ORs in the maps it received
            self.known = np.stack([np.logical_or.reduce(self.known[ok[i]], axis=0) for i in range(self.n)])
        if self.recv:
            snap = {"pos": self.pos.copy(), "vel": self.vel[:, :2].copy(), "battery": self.batteries.copy(),
                    "state": self.search_states.copy(), "delegated": self.delegated.copy(),
                    "busy": np.array([i in self.reroute or self.recovering[i] > 0 for i in range(self.n)]),
                    "accepted": self.accepted_from.copy()}
            newly = self.tab.exchange(ok, snap, self.current_step)
            for i in list(self.reroute):        # release a helper when it hears of the rescue
                tx, ty = self.reroute[i]
                for v in np.flatnonzero(newly[i]):
                    if math.hypot(tx - self.event_est[v, 0], ty - self.event_est[v, 1]) < self.REROUTE_RELEASE:
                        self.reroute.pop(i, None)
                        break

    # ── Coverage ──────────────────────────────────────────────────────────────
    def _cell_of(self, x: float, y: float) -> Tuple[int, int]:
        return int((x / self.CELL) + self.GRID / 2), int((y / self.CELL) + self.GRID / 2)

    def _mark_coverage(self, i: int) -> int:
        gx, gy = self._cell_of(self.pos[i, 0], self.pos[i, 1])
        x0, x1 = max(0, gx - 2), min(self.GRID, gx + 3)
        y0, y1 = max(0, gy - 2), min(self.GRID, gy + 3)
        if x0 >= x1 or y0 >= y1:
            return 0
        patch = self.coverage_map[x0:x1, y0:y1]
        new = int((~patch).sum())
        patch[:] = True
        self.known[i, x0:x1, y0:y1] = True
        if self.recv:
            self.own_known[i, x0:x1, y0:y1] = True
        return new

    def _split_new_cells(self) -> np.ndarray:
        """Cells nobody had covered before this step, shared equally among the drones that see them."""
        fp = np.zeros((self.n, self.GRID, self.GRID), dtype=bool)
        for i in range(self.n):
            if self.alive[i]:
                gx, gy = self._cell_of(self.pos[i, 0], self.pos[i, 1])
                fp[i, max(0, gx - 2):max(0, gx + 3), max(0, gy - 2):max(0, gy + 3)] = True
        fp &= ~self.coverage_map
        k = fp.sum(axis=0)
        return (fp / np.maximum(k, 1)).sum(axis=(1, 2))

    # ── Collisions ────────────────────────────────────────────────────────────
    def _collisions(self) -> np.ndarray:
        d = self.pos[:, None, :2] - self.pos[None, :, :2]
        dist = np.hypot(d[..., 0], d[..., 1])
        np.fill_diagonal(dist, np.inf)
        live = self.alive[:, None] & self.alive[None, :]
        hit = ((dist < self.cfg.collision_dist) & live).any(axis=1)
        return hit & (self.recovering == 0)

    def _handle_collision(self, i: int) -> None:
        self.collision_count[i] += 1
        self.recovering[i] = self.RECOVERY_STEPS
        self.search_states[i] = int(SearchState.PATROL)
        self.blob.pop(i, None)
        # DisasterEnv lifts the drone 10 m clear; here: push the pair 3 m apart
        d = self.pos[i, :2] - self.pos[:, :2]
        dist = np.hypot(d[:, 0], d[:, 1])
        dist[i] = np.inf
        j = int(np.argmin(dist))
        u = d[j] / max(dist[j], 1e-6) if dist[j] > 1e-6 else np.array([1.0, 0.0])
        self.pos[i, :2] += u * 1.5
        self.vel[i] = 0.0

    # ── Audio (WP-0 AudioSimulator model, seeded) ─────────────────────────────
    def _active_victims(self) -> List[int]:
        return [k for k in range(len(self.victims)) if k not in self.rescued_indices]

    def _nearest_victim_dist(self, i: int) -> float:
        act = self._active_victims()
        if not act:
            return float("inf")
        return min(math.hypot(self.pos[i, 0] - self.victims[k][0], self.pos[i, 1] - self.victims[k][1]) for k in act)

    def _audio_frame(self, i: int) -> Tuple[bool, float, float, int]:
        """(vad, doa, range_est, victim_index) for drone i."""
        act = self._active_victims()
        if not act:
            return False, 0.0, math.inf, -1
        px, py = self.pos[i, 0], self.pos[i, 1]
        dists = [math.hypot(self.victims[k][0] - px, self.victims[k][1] - py) for k in act]
        j = int(np.argmin(dists))
        k, dist = act[j], dists[j]
        if self.scn is not None:
            return self._audio_frame_measured(k, dist, px, py)
        if dist > self.cfg.acoustic_radius:
            return False, 0.0, math.inf, -1
        g = self.rng.standard_normal(4)
        signal = self.source_level / max(dist ** 2, 0.25)
        prop = 0.5 + 0.15 * abs(g[0]) + 0.08 * abs(g[1]) + abs(0.05 * g[2])
        ghdss = _GHDSS_MEAN_DB + _GHDSS_STD_DB * g[3]
        residual = prop * 10 ** (-ghdss / 10.0)
        snr_lin = signal / max(residual, 1e-12)
        snr_db = 10.0 * math.log10(snr_lin + 1e-12)
        rng_est = math.sqrt(self.source_level / max(snr_lin * _NOMINAL_RESIDUAL, 1e-12))
        bearing = math.atan2(self.victims[k][1] - py, self.victims[k][0] - px)
        snr_factor = max(0.1, 1.0 - min(1.0, max(snr_db, 0.0) / 30.0))
        doa = bearing + self.rng.normal(0.0, math.radians(self.cfg.doa_noise_deg) * snr_factor)
        doa = (doa + math.pi) % (2 * math.pi) - math.pi
        voice = signal * 0.65 * max(0.0, 1.0 - dist * 0.007)
        vad = voice > _VAD_ENERGY and snr_db > _VAD_SNR_DB
        return vad, doa, rng_est, k

    def _update_audio(self, i: int) -> None:
        if self.recovering[i] > 0 or self.delegated[i] or not self.alive[i]:
            return
        if self.scn is not None and i in self.blob:
            self._blob_step(i)
            return
        vad, doa, rng_est, k = self._audio_frame(i)
        if vad:
            if math.isnan(self.first_vad_time[k]):
                self.first_vad_time[k] = self.sim_time
            self.doa[i] = doa
            self.range_est[i] = rng_est
            self.lock_silence[i] = 0
            if self.search_states[i] == SearchState.PATROL:
                self.search_states[i] = int(SearchState.AUDIO_LOCK)
                self.reroute.pop(i, None)
                est = self._estimate_source(i)
                self._reroute_nearby(est, exclude=i)
        elif self.search_states[i] != SearchState.PATROL:
            self.lock_silence[i] += 1
            if self.lock_silence[i] >= self.LOCK_TIMEOUT:
                self.search_states[i] = int(SearchState.PATROL)
                self.range_est[i] = math.inf
        if self.scn is not None and self.search_states[i] == SearchState.PATROL and i not in self.reroute:
            self._thermal_scan(i)

    def _estimate_source(self, i: int) -> Tuple[float, float]:
        r = self.range_est[i] if math.isfinite(self.range_est[i]) else self.cfg.acoustic_radius
        return (float(self.pos[i, 0] + r * math.cos(self.doa[i])),
                float(self.pos[i, 1] + r * math.sin(self.doa[i])))

    def _reroute_nearby(self, target: Tuple[float, float], exclude: int) -> None:
        """Locking drone picks the 2 nearest free drones from its neighbour table and
        broadcasts the target; each pick receives it only if the packet arrives."""
        if self.recv:
            if not self.cfg.scripted_help:
                return
            cands = sorted((math.hypot(self.tab.pos[exclude, j, 0] - target[0],
                                       self.tab.pos[exclude, j, 1] - target[1]), j)
                           for j in self.tab.free_candidates(exclude, self.current_step))
            for _, j in cands[: self.N_REROUTE_DRONES]:
                if self._send(exclude, j) and self._can_help(j):
                    self.reroute[j] = target
            return
        cands = []
        for j in range(self.n):
            if j == exclude or self.delegated[j] or j in self.reroute or not self.alive[j]:
                continue
            if self.search_states[j] != SearchState.PATROL or not self.nbr_known[exclude, j]:
                continue
            p = self.nbr_pos[exclude, j]
            cands.append((math.hypot(p[0] - target[0], p[1] - target[1]), j))
        cands.sort()
        for _, j in cands[: self.N_REROUTE_DRONES]:
            if self._send(exclude, j):
                self.reroute[j] = target

    def _can_help(self, j: int) -> bool:
        """Drone j's own decision (its own state only): free to follow a request?"""
        return bool(self.alive[j] and not self.delegated[j] and j not in self.reroute
                    and self.recovering[j] == 0 and self.search_states[j] == SearchState.PATROL)

    # ── Visual confirmation (WP-0 YoloDetector rule) ──────────────────────────
    def _attempt_visual_confirmation(self, i: int, info: dict) -> float:
        act = self._active_victims()
        if not act:
            return 0.0
        px, py = self.pos[i, 0], self.pos[i, 1]
        dists = [math.hypot(self.victims[k][0] - px, self.victims[k][1] - py) for k in act]
        j = int(np.argmin(dists))
        k, dist = act[j], dists[j]
        if self.scn is not None:
            occ = float(self.occlusion[k])
            p = 1.0 - (1.0 - self.scn.camera.p(dist, occ)) * (1.0 - self.scn.thermal.p(dist, occ))
            if self.rng.random() >= p:
                return 0.0
            self.blob.pop(i, None)
        elif dist > _DETECT_CONFIRM_DIST:
            return 0.0
        est = self._estimate_source(i)
        self.rescued_indices.append(k)
        self.rescue_time[k] = self.sim_time
        err = math.hypot(est[0] - self.victims[k][0], est[1] - self.victims[k][1])
        self.rescue_log.append({"step": self.current_step, "time_s": self.sim_time, "drone": self.drone_ids[i],
                                "victim": k, "estimated_xy": est, "true_xy": self.victims[k],
                                "localisation_error_m": err})
        info.update({"rescue": True, "victim_index": k, "survivor_xy": est, "localisation_error_m": err})
        self.search_states[i] = int(SearchState.PATROL)
        self.doa[i] = 0.0
        self.range_est[i] = math.inf
        if self.recv:                                 # others learn of it by message only
            self.event_est[k] = est
            self.tab.rescues[i, k] = self.tab.own_rescues[i, k] = True
            return self.cfg.reward.rescue
        for j2, (tx, ty) in list(self.reroute.items()):
            if math.hypot(tx - est[0], ty - est[1]) < self.REROUTE_RELEASE:
                del self.reroute[j2]
        return self.cfg.reward.rescue

    # ── Measured scenario sensor models (configs/scenario_sensor_models.yaml) ──
    def _generate_scenario_world(self) -> None:
        """World generation only (ground truth builds the scene, as in Unreal): per-victim
        occlusion from scenarios.yaml; hot spots uniform over the patrol disk, >= 10 m
        from every victim."""
        lo, hi = self.scn.occlusion_range
        nv = len(self.victims)
        self.occlusion = self.rng.uniform(lo, hi, size=nv) if nv else np.zeros(0)
        spots = []
        while len(spots) < self.scn.hot_spots:
            r = self.PATROL_RADIUS * math.sqrt(self.rng.random())
            a = self.rng.uniform(0, 2 * math.pi)
            x, y = r * math.cos(a), r * math.sin(a)
            if all(math.hypot(x - vx, y - vy) >= 10.0 for vx, vy in self.victims):
                spots.append((x, y))
        self.hot_spots = spots
        self.rejected = np.zeros((self.n, nv + len(spots)), dtype=bool)   # per drone: blobs ruled out

    def _audio_frame_measured(self, k: int, dist: float, px: float, py: float):
        """VAD hit with the measured detection probability, DoA error from the measured
        sigma(d), range estimate with the WP-0 received-level estimator's noise."""
        if dist > self.scn.audio.max_range():
            return False, 0.0, math.inf, -1
        g = self.rng.standard_normal(4)
        prop = 0.5 + 0.15 * abs(g[0]) + 0.08 * abs(g[1]) + abs(0.05 * g[2])
        residual = prop * 10 ** (-(_GHDSS_MEAN_DB + _GHDSS_STD_DB * g[3]) / 10.0)
        rng_est = dist * math.sqrt(residual / _NOMINAL_RESIDUAL)
        vad = self.rng.random() < self.scn.audio.p(dist)
        bearing = math.atan2(self.victims[k][1] - py, self.victims[k][0] - px)
        doa = bearing + self.rng.normal(0.0, self.scn.doa_sigma_rad(dist))
        doa = (doa + math.pi) % (2 * math.pi) - math.pi
        return vad, doa, rng_est, k

    def _target_xy(self, t: int) -> Tuple[float, float]:
        nv = len(self.victims)
        return self.victims[t] if t < nv else self.hot_spots[t - nv]

    def _thermal_scan(self, i: int) -> None:
        """Thermal camera during patrol: each visible hot blob (victim or hot spot) is
        detected with its measured per-frame probability; the drone diverts to the
        nearest detection."""
        px, py = self.pos[i, 0], self.pos[i, 1]
        nv = len(self.victims)
        hits = []
        rmax_v = self.scn.thermal.max_range()
        for k in self._active_victims():
            if self.rejected[i, k]:
                continue
            d = math.hypot(self.victims[k][0] - px, self.victims[k][1] - py)
            if d <= rmax_v and self.rng.random() < self.scn.thermal.p(d, float(self.occlusion[k])):
                hits.append((d, k))
        if self.scn.thermal_false_alarm is not None:
            rmax_h = self.scn.thermal_false_alarm.max_range()
            for h, (hx, hy) in enumerate(self.hot_spots):
                if self.rejected[i, nv + h]:
                    continue
                d = math.hypot(hx - px, hy - py)
                if d <= rmax_h and self.rng.random() < self.scn.thermal_false_alarm.p(d):
                    hits.append((d, nv + h))
        if not hits:
            return
        _, t = min(hits)
        self.blob[i] = (t, self._target_xy(t))
        self.blob_near[i] = 0
        if t >= nv:
            self.false_alarm_diversions += 1
        self.search_states[i] = int(SearchState.AUDIO_LOCK)
        self._blob_step(i)

    def _blob_step(self, i: int) -> None:
        """Home on a thermal blob; reject it after LOCK_TIMEOUT steps within CONFIRM_RANGE
        without a confirmation (the same patience as an audio lock in DisasterEnv)."""
        t, (bx, by) = self.blob[i]
        nv = len(self.victims)
        if t < nv and t in self.rescued_indices:
            self.blob.pop(i)
            self.search_states[i] = int(SearchState.PATROL)
            self.range_est[i] = math.inf
            return
        if t >= nv:
            self.false_alarm_steps += 1
        d = math.hypot(bx - self.pos[i, 0], by - self.pos[i, 1])
        self.doa[i] = math.atan2(by - self.pos[i, 1], bx - self.pos[i, 0])
        self.range_est[i] = d
        if d < self.CONFIRM_RANGE:
            self.blob_near[i] += 1
        if self.blob_near[i] >= self.LOCK_TIMEOUT:
            self.rejected[i, t] = True
            self.blob.pop(i)
            self.search_states[i] = int(SearchState.PATROL)
            self.range_est[i] = math.inf

    # ── Battery delegation ────────────────────────────────────────────────────
    def _check_battery_delegation(self) -> None:
        for i in range(self.n):
            if not self.alive[i]:
                continue
            if not self.delegated[i] and self.batteries[i] <= self.BATTERY_DELEGATE:
                self.delegated[i] = True
                self.delegation_events += 1
                self.search_states[i] = int(SearchState.PATROL)
                self.reroute.pop(i, None)
                self.blob.pop(i, None)
                self.pending_delegation[i] = None
        if self.recv:
            self._handover_requests()
            return
        for i in list(self.pending_delegation):
            px, py = self.pos[i, 0], self.pos[i, 1]
            best, best_d = None, math.inf
            for j in range(self.n):
                if j == i or self.delegated[j] or not self.alive[j] or self.batteries[j] <= self.BATTERY_HEALTHY:
                    continue
                if not self.nbr_known[i, j]:
                    continue
                q = self.nbr_pos[i, j]
                d = math.hypot(q[0] - px, q[1] - py)
                if d < best_d:
                    best, best_d = j, d
            if best is None:
                del self.pending_delegation[i]      # nobody healthy: give up
            elif best in self.reroute:
                continue                            # busy, retry next step
            elif self._send(i, best):
                self.reroute[best] = (float(px), float(py))
                del self.pending_delegation[i]

    def _handover_requests(self) -> None:
        """Received mode: repeat the hand-over request until an acknowledgement is *heard*."""
        for i in list(self.pending_delegation):
            rec = self._handover.setdefault(i, {"cand": None, "steps": 0})
            rec["steps"] += 1
            c = rec["cand"]
            acked = c is not None and self.tab.accepted[i, c] == i
            if acked or rec["steps"] > HANDOVER_TIMEOUT or not self.alive[i] or not self.cfg.scripted_help:
                del self.pending_delegation[i]
                continue
            step = self.current_step
            if c is None or step - self.tab.step[i, c] > HELPER_MAX_AGE or self.tab.busy[i, c]:
                cands = sorted((math.hypot(self.tab.pos[i, j, 0] - self.pos[i, 0],
                                           self.tab.pos[i, j, 1] - self.pos[i, 1]), j)
                               for j in self.tab.free_candidates(i, step)
                               if self.tab.battery[i, j] > self.BATTERY_HEALTHY)
                c = rec["cand"] = cands[0][1] if cands else None
            if c is not None and self._send(i, c) and self.accepted_from[c] != i and self._can_help(c) \
                    and self.batteries[c] > self.BATTERY_HEALTHY:
                self.reroute[c] = (float(self.pos[i, 0]), float(self.pos[i, 1]))
                self.accepted_from[c] = i

    # ── Observations ──────────────────────────────────────────────────────────
    def _extras_all(self) -> np.ndarray:
        """[N, 18] extra features from each drone's own coverage knowledge."""
        n = self.n
        kn = self.own_known if self.recv and not self.cfg.policy_comms else self.known
        gx = ((self.pos[:, 0] / self.CELL) + self.GRID / 2).astype(int)
        gy = ((self.pos[:, 1] / self.CELL) + self.GRID / 2).astype(int)
        cx = gx[:, None] + self._near_dx[None]
        cy = gy[:, None] + self._near_dy[None]
        valid = (cx >= 0) & (cx < self.GRID) & (cy >= 0) & (cy < self.GRID)
        cxc, cyc = np.clip(cx, 0, self.GRID - 1), np.clip(cy, 0, self.GRID - 1)
        ii = np.broadcast_to(np.arange(n)[:, None], cx.shape)
        unseen = (~kn[ii, cxc, cyc]) & self.cell_in_disk[cxc, cyc] & valid
        offs = (np.arange(n)[:, None] * 8 + self._near_sec[None]).ravel()
        near = np.bincount(offs, weights=unseen.ravel(), minlength=8 * n).reshape(n, 8) / self._near_count
        blocks = 1.0 - kn.view(np.uint8).reshape(n, 15, 10, 15, 10).sum(axis=(2, 4), dtype=np.int32).reshape(n, -1) / 100.0
        rel = self._block_xy[None] - self.pos[:, None, :2]
        sec = ((np.arctan2(rel[..., 1], rel[..., 0]) + np.pi) / (2 * np.pi) * 8).astype(int) % 8
        w = self._block_in.astype(np.float64)[None]
        offs = (np.arange(n)[:, None] * 8 + sec).ravel()
        num = np.bincount(offs, weights=(blocks * w).ravel(), minlength=8 * n).reshape(n, 8)
        den = np.bincount(offs, weights=np.broadcast_to(w, blocks.shape).ravel(), minlength=8 * n).reshape(n, 8)
        far = num / np.maximum(den, 1.0)
        t_left = np.full((n, 1), 1.0 - self.current_step / self.max_steps)
        if self.recv:      # rescues this drone knows of, / 10 (the number of missing is not assumed known)
            resc = np.array([[self.tab.rescue_count(i, not self.cfg.policy_comms) / 10.0] for i in range(n)])
        else:
            resc = np.full((n, 1), len(self.rescued_indices) / max(1, len(self.victims)))
        return np.concatenate([t_left, resc, near, far], axis=1)

    def _get_obs(self) -> Dict[str, np.ndarray]:
        obs = {}
        extras = self._extras_all() if self.cfg.obs_extras else None
        for i, d in enumerate(self.drone_ids):
            ego = np.concatenate([self.pos[i], self.vel[i],
                                  [self.batteries[i], float(self.search_states[i]), self.doa[i]],
                                  [1.0, 1.0, 1.0]])
            others = [j for j in range(self.n) if j != i]
            nbr = self.nbr_pos[i, others].ravel()
            if self.recv and not self.cfg.policy_comms:
                nbr = np.zeros_like(nbr)
            parts = [ego, nbr]
            if self.cfg.obs_extras:
                parts.append(extras[i])
            obs[d] = np.concatenate(parts).astype(np.float32)
        return obs

    def obs_dim(self) -> int:
        return 12 + 3 * (self.n - 1) + (self.N_EXTRAS if self.cfg.obs_extras else 0)

    def policy_inputs(self, obs: Dict[str, np.ndarray]) -> dict:
        """Structured, normalised inputs for the learned policies (N-agnostic)."""
        n = self.n
        o = np.stack([obs[d] for d in self.drone_ids]).astype(np.float32)
        ego = o[:, :12].copy()
        ego[:, 0:3] /= 150.0
        ego[:, 3:6] /= self.MAX_SPEED
        ego[:, 6] /= 100.0
        ego[:, 7] /= 2.0
        ego[:, 8] /= math.pi
        extras = o[:, 12 + 3 * (n - 1):] if self.cfg.obs_extras else np.zeros((n, 0), np.float32)
        local = np.concatenate([ego, extras], axis=1)
        nbr = o[:, 12:12 + 3 * (n - 1)].reshape(n, n - 1, 3)
        rel = (nbr - o[:, None, 0:3]) / 150.0
        others = np.array([[j for j in range(n) if j != i] for i in range(n)]).reshape(n, n - 1)
        mask = np.take_along_axis(self.nbr_known, others, axis=1)
        rel = rel * mask[..., None]
        adj = self.delivered.copy()
        # Critic-only global state (centralised training): true coverage, rescued, time
        glob = np.array([self.coverage_fraction(), len(self.rescued_indices) / max(1, len(self.victims)),
                         1.0 - self.current_step / self.max_steps], dtype=np.float32)
        if self.recv:
            tok, tok_mask = self.tab.tokens(self.pos, self.current_step)
            if not self.cfg.policy_comms:
                tok, tok_mask = np.zeros_like(tok), np.zeros_like(tok_mask)
            return {"local": local.astype(np.float32), "tok": tok, "tok_mask": tok_mask,
                    "glob": np.repeat(glob[None], n, axis=0)}
        return {"local": local.astype(np.float32), "nbr_rel": rel.astype(np.float32),
                "nbr_mask": mask, "adj": adj, "glob": np.repeat(glob[None], n, axis=0)}

    # ── Episode metrics (PROJECT_PLAN §6) ─────────────────────────────────────
    def episode_metrics(self) -> dict:
        nv = len(self.victims)
        conf = [k for k in range(nv) if not math.isnan(self.rescue_time[k])]
        resp = [self.rescue_time[k] - self.first_vad_time[k] for k in conf if not math.isnan(self.first_vad_time[k])]
        all_rescued = len(conf) == nv
        t_end = self.max_steps * self.cfg.dt
        m = self._metrics(nv, conf, resp, all_rescued, t_end)
        if self.recv:       # names say what they are (configs/RETRAIN_PROTOCOL.md)
            m["horizon_time_s"] = m.pop("time_to_all_rescued_s")
            m["detection_to_confirmation_s"] = m.pop("first_response_time_s")
            m["detection_to_confirmation_n"] = len(resp)
        return m

    def _metrics(self, nv, conf, resp, all_rescued, t_end) -> dict:
        return {
            "n_drones": self.n,
            "n_victims": nv,
            "victims_rescued": len(conf),
            "rescue_success_rate": len(conf) / max(1, nv),
            "first_response_time_s": float(np.mean(resp)) if resp else math.nan,
            "time_to_all_rescued_s": (max(self.rescue_time) if nv else 0.0) if all_rescued else t_end,
            "all_rescued_censored": int(not all_rescued),
            "coverage_pct": 100.0 * self.coverage_fraction(),
            "collisions": int(self.collision_count.sum()),
            "collision_episode": int(self.collision_count.sum() > 0),
            "drone_steps": int(self.n * self.current_step),
            "energy_wh": float(self.energy_wh.sum()),
            "delegation_events": int(self.delegation_events),
            "drones_lost": int((~self.alive).sum()),
            "sim_time_s": self.sim_time,
            "steps": self.current_step,
            "localisation_error_m": float(np.mean([r["localisation_error_m"] for r in self.rescue_log]))
            if self.rescue_log else math.nan,
            **({"scenario": self.scn.name, "false_alarm_diversions": self.false_alarm_diversions,
                "false_alarm_time_s": self.false_alarm_steps * self.cfg.dt} if self.scn is not None else {}),
        }

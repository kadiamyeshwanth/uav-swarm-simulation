"""
sensors.py — UAV Swarm Sensor Suite
====================================
Ported and extended from BTP-RL-Airsim/sensors/ with multi-drone support.

Sensors per drone
-----------------
  LidarSensor      — 16-channel LiDAR → 8-sector obstacle map + 3-zone summary
  DistanceSensor   — Downward-facing sonar → ground clearance (critical for terrain!)
  IMUSensor        — Accelerometer + gyro → roll/pitch/yaw rates
  GPSSensor        — NED position (metric) via AirSim state
  MagnetometerSensor — Compass heading from magnetic field

Usage
-----
    suite = SwarmSensorSuite(client, "Drone1", lidar_name="LidarSensor1")
    obs   = suite.read_all()          # dict of all sensor readings
    zones = suite.lidar.get_zones()   # (left, center, right) normalised [0,1]
    clearance = suite.distance.get_clearance()   # metres above ground
"""

import math
import numpy as np
from swarmsar.sim.airsim_client import airsim
from typing import Tuple, Optional, List, Dict


# ══════════════════════════════════════════════════════════════════════════════
# LiDAR  — ported + extended from BTP-RL-Airsim/sensors/lidar.py
# ══════════════════════════════════════════════════════════════════════════════
class LidarSensor:
    """
    16-channel LiDAR providing per-sector obstacle distances.
    Filters points to the drone's flight level before computing distances.
    """

    DANGER_DIST  = 4.0   # m — immediate evasion required
    WARNING_DIST = 8.0   # m — start slowing down / steering

    def __init__(self, client: airsim.MultirotorClient,
                 drone_name: str,
                 lidar_name: str = "LidarSensor1",
                 max_range: float = 40.0,
                 flight_tol: float = 3.0):
        self.client      = client
        self.drone_name  = drone_name
        self.lidar_name  = lidar_name
        self.max_range   = max_range
        self.flight_tol  = flight_tol   # vertical tolerance around cruise alt

    def _raw_filtered(self) -> Optional[np.ndarray]:
        """Return flight-level-filtered XY point cloud, or None."""
        try:
            data = self.client.getLidarData(
                lidar_name=self.lidar_name, vehicle_name=self.drone_name)
            if not data or len(data.point_cloud) < 3:
                return None
            pts = np.array(data.point_cloud, dtype=np.float32).reshape(-1, 3)
            mask = (pts[:, 2] > -self.flight_tol) & (pts[:, 2] < self.flight_tol)
            pts  = pts[mask]
            return pts if len(pts) > 0 else None
        except Exception:
            return None

    def get_zones(self) -> Tuple[float, float, float]:
        """
        3-zone obstacle reading: (left, center, right) normalised by max_range.
        1.0 = clear,  0.0 = right on top of obstacle.
        """
        pts = self._raw_filtered()
        if pts is None:
            return 1.0, 1.0, 1.0

        dists  = np.linalg.norm(pts[:, :2], axis=1)
        angles = np.arctan2(pts[:, 1], pts[:, 0])

        L = dists[(angles >  math.pi/6) & (angles <=  math.pi)]
        C = dists[(angles >= -math.pi/6) & (angles <=  math.pi/6)]
        R = dists[(angles < -math.pi/6) & (angles >= -math.pi)]

        left   = float(np.min(L)) if len(L) > 0 else self.max_range
        center = float(np.min(C)) if len(C) > 0 else self.max_range
        right  = float(np.min(R)) if len(R) > 0 else self.max_range

        return (min(left/self.max_range, 1.0),
                min(center/self.max_range, 1.0),
                min(right/self.max_range, 1.0))

    def get_sector_map(self, n_sectors: int = 8) -> List[float]:
        """
        n_sectors-sector obstacle map (normalised distances).
        Index 0 = forward (0°), increases CCW.
        """
        pts = self._raw_filtered()
        if pts is None:
            return [1.0] * n_sectors

        dists  = np.linalg.norm(pts[:, :2], axis=1)
        angles = np.arctan2(pts[:, 1], pts[:, 0])

        result = [1.0] * n_sectors
        span   = 2 * math.pi / n_sectors
        for s in range(n_sectors):
            lo = -math.pi + s * span
            hi = lo + span
            mask = (angles >= lo) & (angles < hi)
            if np.any(mask):
                result[s] = min(float(np.min(dists[mask])) / self.max_range, 1.0)
        return result

    def obstacle_level(self) -> int:
        """0=CLEAR, 1=WARNING, 2=DANGER based on closest obstacle."""
        l, c, r = self.get_zones()
        min_dist = min(l, c, r) * self.max_range
        if min_dist < self.DANGER_DIST:
            return 2
        if min_dist < self.WARNING_DIST:
            return 1
        return 0

    def evasion_vector(self) -> Tuple[float, float]:
        """
        Compute a normalised (vx, vy) repulsion vector away from obstacles.
        Returns (0, 0) when clear.
        """
        pts = self._raw_filtered()
        if pts is None:
            return 0.0, 0.0

        dists  = np.linalg.norm(pts[:, :2], axis=1)
        angles = np.arctan2(pts[:, 1], pts[:, 0])
        near   = dists < self.WARNING_DIST
        if not np.any(near):
            return 0.0, 0.0

        evx = ely = 0.0
        for d, a in zip(dists[near], angles[near], strict=True):
            strength = (self.WARNING_DIST - d) / self.WARNING_DIST
            evx -= math.cos(a) * strength
            ely -= math.sin(a) * strength

        mag = math.hypot(evx, ely)
        if mag > 0.01:
            evx /= mag
            ely /= mag
        return evx, ely


# ══════════════════════════════════════════════════════════════════════════════
# DISTANCE SENSOR  — ground clearance (critical: prevents terrain collisions)
# ══════════════════════════════════════════════════════════════════════════════
class DistanceSensor:
    """Downward-facing sonar / distance sensor for ground clearance."""

    def __init__(self, client: airsim.MultirotorClient, drone_name: str):
        self.client     = client
        self.drone_name = drone_name

    def get_clearance(self) -> float:
        """Height above ground in metres, or 99.0 if unavailable."""
        try:
            data = self.client.getDistanceSensorData(vehicle_name=self.drone_name)
            return float(data.distance) if data.distance > 0 else 99.0
        except Exception:
            return 99.0

    def is_too_low(self, min_clearance: float = 3.0) -> bool:
        return self.get_clearance() < min_clearance


# ══════════════════════════════════════════════════════════════════════════════
# IMU SENSOR
# ══════════════════════════════════════════════════════════════════════════════
class IMUSensor:
    """Inertial Measurement Unit: linear acceleration + angular velocity."""

    def __init__(self, client: airsim.MultirotorClient, drone_name: str):
        self.client     = client
        self.drone_name = drone_name

    def get_acceleration(self) -> Tuple[float, float, float]:
        """Linear acceleration (m/s²) in drone body frame."""
        try:
            d = self.client.getImuData(vehicle_name=self.drone_name)
            a = d.linear_acceleration
            return float(a.x_val), float(a.y_val), float(a.z_val)
        except Exception:
            return 0.0, 0.0, 0.0

    def get_angular_velocity(self) -> Tuple[float, float, float]:
        """Angular velocity (rad/s): roll_rate, pitch_rate, yaw_rate."""
        try:
            d = self.client.getImuData(vehicle_name=self.drone_name)
            w = d.angular_velocity
            return float(w.x_val), float(w.y_val), float(w.z_val)
        except Exception:
            return 0.0, 0.0, 0.0

    def get_euler_angles(self) -> Tuple[float, float, float]:
        """Roll, pitch, yaw in radians."""
        try:
            d     = self.client.getImuData(vehicle_name=self.drone_name)
            euler = airsim.to_eularian_angles(d.orientation)
            return float(euler[0]), float(euler[1]), float(euler[2])
        except Exception:
            return 0.0, 0.0, 0.0


# ══════════════════════════════════════════════════════════════════════════════
# GPS SENSOR
# ══════════════════════════════════════════════════════════════════════════════
class GPSSensor:
    """GPS returning NED position from AirSim state (metric, not lat/lon)."""

    def __init__(self, client: airsim.MultirotorClient, drone_name: str):
        self.client     = client
        self.drone_name = drone_name

    def get_ned_position(self) -> Tuple[float, float, float]:
        """(x, y, z) in AirSim NED metres."""
        try:
            s   = self.client.getMultirotorState(vehicle_name=self.drone_name)
            pos = s.kinematics_estimated.position
            return float(pos.x_val), float(pos.y_val), float(pos.z_val)
        except Exception:
            return 0.0, 0.0, 0.0

    def get_velocity(self) -> Tuple[float, float, float]:
        """(vx, vy, vz) ground speed in m/s."""
        try:
            s   = self.client.getMultirotorState(vehicle_name=self.drone_name)
            vel = s.kinematics_estimated.linear_velocity
            return float(vel.x_val), float(vel.y_val), float(vel.z_val)
        except Exception:
            return 0.0, 0.0, 0.0


# ══════════════════════════════════════════════════════════════════════════════
# MAGNETOMETER SENSOR
# ══════════════════════════════════════════════════════════════════════════════
class MagnetometerSensor:
    """Compass heading derived from magnetometer."""

    def __init__(self, client: airsim.MultirotorClient, drone_name: str):
        self.client     = client
        self.drone_name = drone_name

    def get_heading_deg(self) -> float:
        """Compass heading in degrees [0, 360), 0 = North."""
        try:
            d  = self.client.getMagnetometerData(vehicle_name=self.drone_name)
            bf = d.magnetic_field_body
            h  = math.degrees(math.atan2(bf.y_val, bf.x_val))
            return h % 360.0
        except Exception:
            return 0.0


# ══════════════════════════════════════════════════════════════════════════════
# UNIFIED SENSOR SUITE — one per drone in the swarm
# ══════════════════════════════════════════════════════════════════════════════
class SwarmSensorSuite:
    """
    Aggregates all sensors for a single drone.
    Provides read_all() for a full sensor snapshot.
    """

    def __init__(self, client: airsim.MultirotorClient,
                 drone_name: str,
                 lidar_name: str = "LidarSensor1"):
        self.drone_name  = drone_name
        self.lidar       = LidarSensor(client, drone_name, lidar_name)
        self.distance    = DistanceSensor(client, drone_name)
        self.imu         = IMUSensor(client, drone_name)
        self.gps         = GPSSensor(client, drone_name)
        self.magnetometer= MagnetometerSensor(client, drone_name)

    def read_all(self) -> Dict:
        """Full sensor snapshot dict."""
        lidar_l, lidar_c, lidar_r = self.lidar.get_zones()
        ax, ay, az  = self.imu.get_acceleration()
        roll, pitch, yaw = self.imu.get_euler_angles()
        gx, gy, gz  = self.gps.get_ned_position()
        vx, vy, vz  = self.gps.get_velocity()
        clearance   = self.distance.get_clearance()
        heading     = self.magnetometer.get_heading_deg()
        obs_level   = self.lidar.obstacle_level()
        ev_x, ev_y  = self.lidar.evasion_vector()

        return {
            "lidar_left":    lidar_l,
            "lidar_center":  lidar_c,
            "lidar_right":   lidar_r,
            "obstacle_level": obs_level,
            "evasion_vx":    ev_x,
            "evasion_vy":    ev_y,
            "ground_clearance": clearance,
            "accel_x":       ax,
            "accel_y":       ay,
            "accel_z":       az,
            "roll":          roll,
            "pitch":         pitch,
            "yaw":           yaw,
            "pos_x":         gx,
            "pos_y":         gy,
            "pos_z":         gz,
            "vel_x":         vx,
            "vel_y":         vy,
            "vel_z":         vz,
            "heading_deg":   heading,
        }

    def is_safe_to_approach(self, approach_angle_rad: float) -> bool:
        """
        True if center LiDAR zone is clear enough to continue approach
        at the given heading.
        """
        l, c, r = self.lidar.get_zones()
        # Project approach direction onto L/C/R zones
        rel = approach_angle_rad % (2 * math.pi)
        if rel < math.pi / 6 or rel > 11 * math.pi / 6:
            clearance_norm = c
        elif rel < math.pi:
            clearance_norm = l
        else:
            clearance_norm = r
        return clearance_norm * self.lidar.max_range > self.lidar.DANGER_DIST

"""A tiny kinematic stand-in for the AirSim RPC client.

It implements only the calls DisasterEnv makes, with each vehicle kept in its
own spawn-relative frame exactly like AirSim does. That lets the mission logic,
the frame conversion and the rescue bookkeeping be tested without Unreal.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Dict, List

from swarmsar.sim.airsim_client import airsim

DT = 0.1  # seconds of motion per velocity command (matches the env's 0.10 s duration)


class _Done:
    def join(self):
        return None


class FakeAirSimClient:
    def __init__(self, spawns: Dict[str, tuple], image_size=(64, 48)):
        self.spawns = spawns
        self.local = {d: [0.0, 0.0, 0.0] for d in spawns}
        self.vel = {d: [0.0, 0.0, 0.0] for d in spawns}
        self.collide_next: Dict[str, bool] = {}
        self.image_size = image_size
        self.calls: List[str] = []

    # ── settings / lifecycle ──────────────────────────────────────────────
    def getSettingsString(self):
        return json.dumps({"Vehicles": {
            d: {"VehicleType": "SimpleFlight", "X": s[0], "Y": s[1], "Z": s[2]}
            for d, s in self.spawns.items()}})

    def confirmConnection(self):
        return True

    def reset(self):
        for d in self.local:
            self.local[d] = [0.0, 0.0, 0.0]
            self.vel[d] = [0.0, 0.0, 0.0]

    def enableApiControl(self, *_a, **_k):
        return None

    def takeoffAsync(self, vehicle_name):
        self.local[vehicle_name][2] = -3.0
        return _Done()

    def moveToPositionAsync(self, x, y, z, velocity, vehicle_name):
        self.local[vehicle_name] = [x, y, z]
        return _Done()

    def moveByVelocityZAsync(self, vx, vy, z, duration, drivetrain=None, yaw_mode=None, vehicle_name=""):
        p = self.local[vehicle_name]
        p[0] += vx * DT
        p[1] += vy * DT
        p[2] = z
        self.vel[vehicle_name] = [vx, vy, 0.0]
        return _Done()

    def hoverAsync(self, vehicle_name):
        self.vel[vehicle_name] = [0.0, 0.0, 0.0]
        return _Done()

    # ── state ─────────────────────────────────────────────────────────────
    def getMultirotorState(self, vehicle_name):
        p, v = self.local[vehicle_name], self.vel[vehicle_name]
        kin = SimpleNamespace(
            position=airsim.Vector3r(*p),
            linear_velocity=airsim.Vector3r(*v),
            orientation=airsim.Quaternionr(),
        )
        return SimpleNamespace(kinematics_estimated=kin)

    def simGetCollisionInfo(self, vehicle_name):
        # Like AirSim: the last contact persists (has_collided stays True) and each new
        # contact gets a newer time_stamp.
        stamps = self.__dict__.setdefault("_collision_ts", {})
        if self.collide_next.pop(vehicle_name, False):
            stamps[vehicle_name] = max(stamps.values(), default=0) + 1
        ts = stamps.get(vehicle_name, 0)
        return SimpleNamespace(has_collided=ts > 0, time_stamp=ts)

    def simSetVehiclePose(self, pose, ignore_collision, vehicle_name):
        pos = pose.position
        self.local[vehicle_name] = [pos.x_val, pos.y_val, pos.z_val]

    # ── sensors (none fitted, like the live settings) ────────────────────
    def getLidarData(self, lidar_name="", vehicle_name=""):
        return SimpleNamespace(point_cloud=[])

    def getDistanceSensorData(self, distance_sensor_name="", vehicle_name=""):
        return SimpleNamespace(distance=0.0)

    # ── camera ────────────────────────────────────────────────────────────
    def simSetCameraPose(self, *_a, **_k):
        return None

    def simGetImages(self, requests, vehicle_name=""):
        w, h = self.image_size
        return [SimpleNamespace(image_data_uint8=bytes(w * h * 3), width=w, height=h)]

    # ── debug drawing ─────────────────────────────────────────────────────
    def simFlushPersistentMarkers(self):
        return None

    def simPlotStrings(self, *_a, **_k):
        return None

    def simPlotPoints(self, *_a, **_k):
        return None

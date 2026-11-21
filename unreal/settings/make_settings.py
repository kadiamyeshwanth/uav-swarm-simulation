"""Generate AirSim 1.8.1 settings.json templates for 1/3/5/7/10 drones.

Each drone gets GPS, IMU, barometer, magnetometer, a downward distance sensor
and a 16-channel LiDAR ("LidarSensor1"), plus two cameras:
  "0"      forward-looking  (RGB + segmentation + infrared)
  "bottom_center" straight down (RGB + segmentation + infrared), for victim search.
  AirSim 1.8.1 only configures its built-in camera names; it does not create new ones.

Segmentation starts with every mesh at ID 0 ("InitMethod": "None"), so the
simulation code tags humans with simSetSegmentationObjectID() and gets clean
ground-truth masks. AirSim's infrared image (ImageType 7) is driven by the same IDs.

Usage:
    python unreal/settings/make_settings.py              # writes all templates
    python unreal/settings/make_settings.py --clock 2.0  # faster-than-real-time
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

DRONE_COUNTS = (1, 3, 5, 7, 10)
SPACING_M = 3.0  # spawn grid spacing (metres)

SCENE, SEGMENTATION, INFRARED = 0, 5, 7


def capture_settings(width: int, height: int) -> list[dict]:
    common = {"Width": width, "Height": height, "FOV_Degrees": 90}
    return [
        {"ImageType": SCENE, **common, "AutoExposureSpeed": 100, "MotionBlurAmount": 0},
        {"ImageType": SEGMENTATION, **common},
        {"ImageType": INFRARED, **common},
    ]


def sensors() -> dict:
    return {
        "Barometer": {"SensorType": 1, "Enabled": True},
        "ImuSensor1": {"SensorType": 2, "Enabled": True},
        "GpsSensor1": {"SensorType": 3, "Enabled": True},
        "Magnetometer": {"SensorType": 4, "Enabled": True},
        "Distance": {
            "SensorType": 5,
            "Enabled": True,
            "MinDistance": 0.2,
            "MaxDistance": 40,
            "X": 0, "Y": 0, "Z": 0.1,
            "Yaw": 0, "Pitch": -90, "Roll": 0,
            "DrawDebugPoints": False,
        },
        "LidarSensor1": {
            "SensorType": 6,
            "Enabled": True,
            "NumberOfChannels": 16,
            "Range": 40,
            "RotationsPerSecond": 10,
            "PointsPerSecond": 10000,
            "X": 0, "Y": 0, "Z": -0.2,
            "Yaw": 0, "Pitch": 0, "Roll": 0,
            "VerticalFOVUpper": 15,
            "VerticalFOVLower": -25,
            "HorizontalFOVStart": 0,
            "HorizontalFOVEnd": 359,
            "DataFrame": "SensorLocalFrame",
            "DrawDebugPoints": False,
        },
    }


def cameras(width: int, height: int) -> dict:
    caps = capture_settings(width, height)
    return {
        "0": {"CaptureSettings": caps, "X": 0.5, "Y": 0.0, "Z": 0.0,
              "Pitch": 0.0, "Roll": 0.0, "Yaw": 0.0},
        "bottom_center": {"CaptureSettings": caps, "X": 0.0, "Y": 0.0, "Z": 0.1,
                   "Pitch": -90.0, "Roll": 0.0, "Yaw": 0.0},
    }


def spawn_positions(n: int) -> list[tuple[float, float]]:
    """Square-ish grid around the origin, rows along X, columns along Y."""
    cols = math.ceil(math.sqrt(n))
    return [((i // cols) * SPACING_M, (i % cols) * SPACING_M) for i in range(n)]


def build(n: int, clock_speed: float) -> dict:
    # Smaller images for big swarms keep the RTX 3050 laptop responsive.
    width, height = (1280, 720) if n <= 3 else (640, 480)
    vehicles = {}
    for i, (x, y) in enumerate(spawn_positions(n), start=1):
        vehicles[f"Drone{i}"] = {
            "VehicleType": "SimpleFlight",
            "X": x, "Y": y, "Z": 0, "Yaw": 0,
            "DefaultVehicleState": "Armed",
            "AutoCreate": True,
            "EnableCollisions": True,
            "AllowAPIAlways": True,
            "Sensors": sensors(),
            "Cameras": cameras(width, height),
        }
    return {
        "SettingsVersion": 1.2,
        "SimMode": "Multirotor",
        "ClockSpeed": clock_speed,
        "ViewMode": "SpringArmChase",
        "LocalHostIp": "127.0.0.1",
        "RpcLibServerPort": 41451,
        "SegmentationSettings": {"InitMethod": "None", "MeshNamingMethod": "OwnerName",
                                 "OverrideExisting": True},
        "CameraDefaults": {"CaptureSettings": capture_settings(width, height)},
        "Vehicles": vehicles,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clock", type=float, default=1.0, help="AirSim ClockSpeed (default 1.0)")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    for n in DRONE_COUNTS:
        path = args.out / f"settings_{n}drones.json"
        path.write_text(json.dumps(build(n, args.clock), indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

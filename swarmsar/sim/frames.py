"""Coordinate frames for multi-vehicle AirSim.

AirSim reports each vehicle's kinematics in that vehicle's *own* local NED
frame, whose origin is the vehicle's spawn point (``X, Y, Z`` in
``settings.json``, measured from the PlayerStart). Debug markers
(``simPlotPoints``) and the victim positions use the shared world NED frame
whose origin is the PlayerStart.

Mission logic must work in one shared frame, so every position read from a
vehicle is converted with ``local_to_world`` and every position command sent
to a vehicle is converted with ``world_to_local``. Velocities are identical in
both frames (the frames differ only by a translation, with Yaw = 0 spawns).
"""

from __future__ import annotations

import json
import re
from typing import Dict, Iterable, List, Sequence, Tuple

Vec3 = Tuple[float, float, float]


def spawn_offsets_from_settings(settings: dict, vehicle_names: Iterable[str]) -> Dict[str, Vec3]:
    """Read each vehicle's spawn position (world NED, metres) from AirSim settings.

    Vehicles missing from the settings, or with no X/Y/Z keys, spawn at the origin.
    Non-zero spawn yaw is rejected because the conversion here is translation-only.
    """
    vehicles = settings.get("Vehicles", {}) or {}
    offsets: Dict[str, Vec3] = {}
    for name in vehicle_names:
        cfg = vehicles.get(name, {}) or {}
        yaw = float(cfg.get("Yaw", 0.0) or 0.0)
        if abs(yaw) > 1e-6:
            raise ValueError(
                f"Vehicle {name} has spawn Yaw={yaw}; only Yaw=0 spawns are supported."
            )
        offsets[name] = (
            float(cfg.get("X", 0.0) or 0.0),
            float(cfg.get("Y", 0.0) or 0.0),
            float(cfg.get("Z", 0.0) or 0.0),
        )
    return offsets


def vehicle_names_from_settings_string(text: str) -> List[str]:
    """Vehicle names in AirSim settings JSON, in natural order (Drone2 before Drone10).

    Returns an empty list when the text is empty, unparsable or has no ``Vehicles``.
    """
    try:
        vehicles = (json.loads(text) if text else {}).get("Vehicles", {}) or {}
    except (ValueError, AttributeError):
        return []

    def natural(name: str):
        return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", name)]

    return sorted(vehicles, key=natural)


def spawn_offsets_from_settings_string(text: str, vehicle_names: Iterable[str]) -> Dict[str, Vec3]:
    """Same as :func:`spawn_offsets_from_settings` for the raw JSON string
    returned by ``client.getSettingsString()``."""
    return spawn_offsets_from_settings(json.loads(text) if text else {}, vehicle_names)


def local_to_world(local: Sequence[float], spawn: Vec3) -> Vec3:
    return (local[0] + spawn[0], local[1] + spawn[1], local[2] + spawn[2])


def world_to_local(world: Sequence[float], spawn: Vec3) -> Vec3:
    return (world[0] - spawn[0], world[1] - spawn[1], world[2] - spawn[2])

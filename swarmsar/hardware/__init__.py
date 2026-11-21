"""
Hardware abstraction layer for UAV simulation and deployment.

This module provides interfaces for both simulated (AirSim) and real hardware backends.
"""

from swarmsar.hardware.interface import (
    HardwareBackend,
    DroneState,
    SensorData,
    CameraConfig,
    MicrophoneConfig,
)

__all__ = [
    "HardwareBackend",
    "DroneState",
    "SensorData",
    "CameraConfig",
    "MicrophoneConfig",
]

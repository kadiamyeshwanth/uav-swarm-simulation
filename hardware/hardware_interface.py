"""
Abstract Hardware Interface — Defines contracts for simulation and real UAV backends.

This enables seamless switching between:
  1. AirSim (software simulation)
  2. Pixhawk + ROS (real multi-rotor)
  3. DJI Tello (lightweight testing)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple, List, Optional, Dict, Any
import numpy as np


@dataclass
class Vector3:
    """3D position vector (NED frame)."""
    x_val: float = 0.0
    y_val: float = 0.0
    z_val: float = 0.0

    def to_np(self) -> np.ndarray:
        return np.array([self.x_val, self.y_val, self.z_val], dtype=np.float32)


@dataclass
class Quaternion:
    """Rotation quaternion (x, y, z, w)."""
    x_val: float = 0.0
    y_val: float = 0.0
    z_val: float = 0.0
    w_val: float = 1.0

    def to_list(self) -> List[float]:
        return [self.x_val, self.y_val, self.z_val, self.w_val]


@dataclass
class DroneState:
    """Complete drone telemetry snapshot."""
    drone_id: str
    timestamp: float
    position: Vector3
    velocity: Vector3
    orientation: Quaternion
    battery_percent: float
    is_airborne: bool
    has_collided: bool
    gps_position: Optional[Vector3] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "drone_id": self.drone_id,
            "timestamp": self.timestamp,
            "position": (self.position.x_val, self.position.y_val, self.position.z_val),
            "velocity": (self.velocity.x_val, self.velocity.y_val, self.velocity.z_val),
            "battery_percent": self.battery_percent,
            "is_airborne": self.is_airborne,
            "has_collided": self.has_collided,
        }


@dataclass
class CameraConfig:
    """Camera hardware specification."""
    resolution_w: int = 1280
    resolution_h: int = 720
    fov_horizontal_deg: float = 90.0
    fov_vertical_deg: float = 56.0
    focal_length_mm: float = 4.2
    sensor_size_mm: float = 6.0


@dataclass
class MicrophoneConfig:
    """Microphone array specification."""
    n_channels: int = 4
    sample_rate_hz: int = 16000
    bit_depth: int = 16
    array_type: str = "square"  # square, linear, custom
    baseline_m: float = 0.10


@dataclass
class SensorData:
    """Single-frame multi-sensor observation."""
    timestamp: float
    drone_id: str
    # Vision
    image_bgra: Optional[np.ndarray] = None
    image_depth: Optional[np.ndarray] = None
    # Audio
    audio_samples: Optional[np.ndarray] = None
    # IMU
    accel: Optional[np.ndarray] = None
    gyro: Optional[np.ndarray] = None
    # Barometer
    pressure_pa: Optional[float] = None
    # Rangefinder / LIDAR
    lidar_distances: Optional[np.ndarray] = None


# ══════════════════════════════════════════════════════════════════════════════
class HardwareBackend(ABC):
    """
    Abstract interface for hardware backends (simulation and real).
    
    All backends must implement these methods to enable transparent
    switching between AirSim simulator and physical hardware.
    """

    def __init__(self, drone_ids: List[str], config: Dict[str, Any]):
        """
        Initialize hardware backend.
        
        Args:
            drone_ids: List of drone identifiers managed by this backend
            config: Backend-specific configuration dict
        """
        self.drone_ids = drone_ids
        self.config = config

    # ── Connection Lifecycle ───────────────────────────────────────────────────

    @abstractmethod
    def connect(self) -> bool:
        """
        Establish connection to hardware (simulator or real).
        
        Returns:
            True if successful, False otherwise.
        """
        pass

    @abstractmethod
    def disconnect(self) -> None:
        """Gracefully shutdown hardware connection."""
        pass

    @abstractmethod
    def is_connected(self) -> bool:
        """Check if backend is currently connected."""
        pass

    # ── Flight Control ────────────────────────────────────────────────────────

    @abstractmethod
    def arm(self, drone_id: str) -> bool:
        """Arm drone (enable motors). Returns True if successful."""
        pass

    @abstractmethod
    def disarm(self, drone_id: str) -> bool:
        """Disarm drone (disable motors). Returns True if successful."""
        pass

    @abstractmethod
    def takeoff(self, drone_id: str, altitude_m: float = 5.0) -> bool:
        """Takeoff to specified altitude. Returns True if successful."""
        pass

    @abstractmethod
    def land(self, drone_id: str) -> bool:
        """Initiate landing sequence. Returns True if successful."""
        pass

    @abstractmethod
    def move_by_velocity(
        self,
        drone_id: str,
        vx: float,
        vy: float,
        vz: float,
        duration_s: float = 0.1,
    ) -> bool:
        """
        Command drone velocity [vx, vy, vz] in m/s.
        
        Args:
            drone_id: Target drone
            vx, vy, vz: Velocity components (NED frame)
            duration_s: Duration of velocity command
            
        Returns:
            True if command accepted, False on error.
        """
        pass

    @abstractmethod
    def move_to_position(
        self,
        drone_id: str,
        x: float,
        y: float,
        z: float,
        velocity_ms: float = 1.0,
    ) -> bool:
        """
        Move drone to absolute world position.
        
        Args:
            drone_id: Target drone
            x, y, z: Target position in NED frame (meters)
            velocity_ms: Speed to target (m/s)
            
        Returns:
            True if waypoint accepted, False on error.
        """
        pass

    @abstractmethod
    def set_yaw(self, drone_id: str, yaw_deg: float, rate_deg_s: float = 30.0) -> bool:
        """Set drone heading. Returns True if successful."""
        pass

    @abstractmethod
    def hover(self, drone_id: str) -> bool:
        """Command drone to hold current position and altitude."""
        pass

    # ── State Query ────────────────────────────────────────────────────────────

    @abstractmethod
    def get_state(self, drone_id: str) -> Optional[DroneState]:
        """
        Query current drone state.
        
        Returns:
            DroneState object, or None on error.
        """
        pass

    # ── Sensor Data Access ────────────────────────────────────────────────────

    @abstractmethod
    def capture_image(
        self,
        drone_id: str,
        camera_index: int = 0,
        image_type: str = "color",  # color, depth, segmentation
    ) -> Optional[np.ndarray]:
        """
        Capture single frame from camera.
        
        Args:
            drone_id: Target drone
            camera_index: Camera ID (0 = forward-facing)
            image_type: Type of image (color, depth, etc.)
            
        Returns:
            numpy array [H, W, C] or None on failure.
        """
        pass

    @abstractmethod
    def capture_audio_frame(self, drone_id: str) -> Optional[np.ndarray]:
        """
        Capture audio frame from microphone array.
        
        Returns:
            numpy array [n_samples, n_channels] or None on failure.
        """
        pass

    @abstractmethod
    def set_gimbal_orientation(
        self,
        drone_id: str,
        pitch_deg: float,
        roll_deg: float = 0.0,
        yaw_deg: float = 0.0,
    ) -> bool:
        """
        Set camera gimbal orientation.
        
        Args:
            drone_id: Target drone
            pitch_deg: Downward tilt (-90 = straight down)
            roll_deg: Roll angle
            yaw_deg: Relative yaw from north
            
        Returns:
            True if successful.
        """
        pass

    # ── Collective Operations ──────────────────────────────────────────────────

    @abstractmethod
    def get_all_states(self) -> Dict[str, Optional[DroneState]]:
        """Query all drone states in swarm."""
        pass

    @abstractmethod
    def reset_world(self) -> bool:
        """Reset simulation environment or arena."""
        pass

    # ── Collision Detection ────────────────────────────────────────────────────

    @abstractmethod
    def has_collision(self, drone_id: str) -> bool:
        """Check if drone has collided with environment."""
        pass

    # ── Configuration ──────────────────────────────────────────────────────────

    @abstractmethod
    def get_config(self) -> Dict[str, Any]:
        """Return hardware configuration (limits, specs)."""
        pass

    @abstractmethod
    def set_config(self, config: Dict[str, Any]) -> bool:
        """Update hardware configuration. Returns True if successful."""
        pass

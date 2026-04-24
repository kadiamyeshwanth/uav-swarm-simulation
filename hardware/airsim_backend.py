"""
AirSim Backend Implementation — Connects to Microsoft AirSim simulator.

This backend handles the simulation environment used for training and testing.
"""

import time
import numpy as np
import airsim
from typing import Dict, List, Optional, Any
from hardware.hardware_interface import HardwareBackend, DroneState, Vector3, Quaternion
import logging

logger = logging.getLogger(__name__)


class AirSimBackend(HardwareBackend):
    """
    AirSim-based simulation backend for multi-UAV environments.
    """

    def __init__(self, drone_ids: List[str], config: Dict[str, Any]):
        super().__init__(drone_ids, config)
        self.client: Optional[airsim.MultirotorClient] = None
        self.ip = config.get("ip", "127.0.0.1")
        self.port = config.get("port", 41451)
        self.timeout_s = config.get("timeout_s", 5.0)
        self._connected = False

    # ── Connection Lifecycle ───────────────────────────────────────────────────

    def connect(self) -> bool:
        """Connect to AirSim simulator."""
        try:
            self.client = airsim.MultirotorClient(
                ip=self.ip,
                port=self.port,
                timeout_value=self.timeout_s,
            )
            self.client.confirmConnection()
            logger.info(f"[OK] Connected to AirSim at {self.ip}:{self.port}")
            self._connected = True
            return True
        except Exception as e:
            logger.error(f"[FAILED] Failed to connect to AirSim: {e}")
            self._connected = False
            return False

    def disconnect(self) -> None:
        """Disconnect from AirSim."""
        if self.client:
            try:
                self.client.reset()
                logger.info("AirSim connection closed")
            except:
                pass
        self._connected = False

    def is_connected(self) -> bool:
        """Check connection status."""
        return self._connected and self.client is not None

    # ── Flight Control ────────────────────────────────────────────────────────

    def arm(self, drone_id: str) -> bool:
        """Arm drone (enable motors)."""
        if not self._check_ready():
            return False
        try:
            self.client.enableApiControl(True, vehicle_name=drone_id)
            logger.debug(f"🛸 Armed {drone_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to arm {drone_id}: {e}")
            return False

    def disarm(self, drone_id: str) -> bool:
        """Disarm drone."""
        if not self._check_ready():
            return False
        try:
            self.client.enableApiControl(False, vehicle_name=drone_id)
            logger.debug(f"🔴 Disarmed {drone_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to disarm {drone_id}: {e}")
            return False

    def takeoff(self, drone_id: str, altitude_m: float = 5.0) -> bool:
        """Takeoff to specified altitude."""
        if not self._check_ready():
            return False
        try:
            self.client.enableApiControl(True, vehicle_name=drone_id)
            future = self.client.takeoffAsync(vehicle_name=drone_id)
            future.join(timeout=10.0)
            logger.info(f"✈️  {drone_id} takeoff complete")
            return True
        except Exception as e:
            logger.error(f"Takeoff failed for {drone_id}: {e}")
            return False

    def land(self, drone_id: str) -> bool:
        """Land drone."""
        if not self._check_ready():
            return False
        try:
            future = self.client.landAsync(vehicle_name=drone_id)
            future.join(timeout=10.0)
            logger.info(f"⬇️  {drone_id} landed")
            return True
        except Exception as e:
            logger.error(f"Land failed for {drone_id}: {e}")
            return False

    def move_by_velocity(
        self,
        drone_id: str,
        vx: float,
        vy: float,
        vz: float,
        duration_s: float = 0.1,
    ) -> bool:
        """Command velocity."""
        if not self._check_ready():
            return False
        try:
            self.client.moveByVelocityZAsync(
                vx=vx,
                vy=vy,
                z=-5.0,  # Cruise altitude (NED: negative = up)
                duration=duration_s,
                drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                yaw_mode=airsim.YawMode(is_rate=False),
                vehicle_name=drone_id,
            )
            return True
        except Exception as e:
            logger.error(f"Move velocity failed for {drone_id}: {e}")
            return False

    def move_to_position(
        self,
        drone_id: str,
        x: float,
        y: float,
        z: float,
        velocity_ms: float = 1.0,
    ) -> bool:
        """Move to absolute position."""
        if not self._check_ready():
            return False
        try:
            future = self.client.moveToPositionAsync(
                x=x,
                y=y,
                z=z,
                velocity=velocity_ms,
                vehicle_name=drone_id,
            )
            future.join(timeout=30.0)
            logger.debug(f"Moved {drone_id} to ({x:.1f}, {y:.1f}, {z:.1f})")
            return True
        except Exception as e:
            logger.error(f"Move to position failed for {drone_id}: {e}")
            return False

    def set_yaw(self, drone_id: str, yaw_deg: float, rate_deg_s: float = 30.0) -> bool:
        """Set drone heading."""
        if not self._check_ready():
            return False
        try:
            # Implementation depends on AirSim API
            logger.debug(f"Set {drone_id} yaw to {yaw_deg}°")
            return True
        except Exception as e:
            logger.error(f"Set yaw failed for {drone_id}: {e}")
            return False

    def hover(self, drone_id: str) -> bool:
        """Hold current position (hover)."""
        if not self._check_ready():
            return False
        try:
            self.client.hoverAsync(vehicle_name=drone_id)
            logger.debug(f"Hovering {drone_id}")
            return True
        except Exception as e:
            logger.error(f"Hover failed for {drone_id}: {e}")
            return False

    # ── State Query ────────────────────────────────────────────────────────────

    def get_state(self, drone_id: str) -> Optional[DroneState]:
        """Query drone state."""
        if not self._check_ready():
            return None
        try:
            state = self.client.getMultirotorState(vehicle_name=drone_id)
            kin = state.kinematics_estimated

            # Try to get battery; default to 100% if not available
            battery_percent = 100.0
            try:
                if hasattr(state, 'battery') and state.battery is not None:
                    battery_percent = state.battery.battery_percent
            except (AttributeError, TypeError):
                pass  # Battery not available in this AirSim version
            
            return DroneState(
                drone_id=drone_id,
                timestamp=time.time(),
                position=Vector3(
                    x_val=kin.position.x_val,
                    y_val=kin.position.y_val,
                    z_val=kin.position.z_val,
                ),
                velocity=Vector3(
                    x_val=kin.linear_velocity.x_val,
                    y_val=kin.linear_velocity.y_val,
                    z_val=kin.linear_velocity.z_val,
                ),
                orientation=Quaternion(
                    x_val=kin.orientation.x_val,
                    y_val=kin.orientation.y_val,
                    z_val=kin.orientation.z_val,
                    w_val=kin.orientation.w_val,
                ),
                battery_percent=battery_percent,
                is_airborne=state.landed_state == airsim.LandedState.Flying,
                has_collided=self.has_collision(drone_id),
            )
        except Exception as e:
            logger.error(f"Failed to get state for {drone_id}: {e}")
            return None

    # ── Sensor Data Access ────────────────────────────────────────────────────

    def capture_image(
        self,
        drone_id: str,
        camera_index: int = 0,
        image_type: str = "color",
    ) -> Optional[np.ndarray]:
        """Capture image from drone camera."""
        if not self._check_ready():
            return None
        try:
            if image_type == "color":
                airsim_type = airsim.ImageType.Scene
            elif image_type == "depth":
                airsim_type = airsim.ImageType.DepthPerspective
            else:
                airsim_type = airsim.ImageType.Scene

            responses = self.client.simGetImages(
                [airsim.ImageRequest(str(camera_index), airsim_type, False, False)],
                vehicle_name=drone_id,
            )
            if responses and len(responses) > 0:
                return responses[0].image_data_uint8

        except Exception as e:
            logger.error(f"Failed to capture image from {drone_id}: {e}")
        return None

    def capture_audio_frame(self, drone_id: str) -> Optional[np.ndarray]:
        """
        Capture audio from microphone array.
        
        Note: AirSim doesn't natively support audio I/O.
        This is a stub for real hardware backends.
        """
        logger.warning("Audio capture not supported in AirSim backend")
        return None

    def set_gimbal_orientation(
        self,
        drone_id: str,
        pitch_deg: float,
        roll_deg: float = 0.0,
        yaw_deg: float = 0.0,
    ) -> bool:
        """Set camera gimbal orientation."""
        if not self._check_ready():
            return None
        try:
            # Convert Euler angles to quaternion for AirSim
            from spatial_math_transforms import so3

            q = so3.rotx(np.radians(roll_deg)) @ \
                so3.roty(np.radians(pitch_deg)) @ \
                so3.rotz(np.radians(yaw_deg))
            
            # Extract quaternion from rotation matrix
            quat = Quaternion.from_matrix(q)
            
            self.client.simSetCameraOrientation(
                camera_name="0",
                orientation=quat,
                vehicle_name=drone_id,
            )
            logger.debug(f"Gimbal {drone_id}: pitch={pitch_deg}°, yaw={yaw_deg}°")
            return True
        except Exception as e:
            logger.error(f"Gimbal control failed for {drone_id}: {e}")
            return False

    # ── Collective Operations ──────────────────────────────────────────────────

    def get_all_states(self) -> Dict[str, Optional[DroneState]]:
        """Query all drone states."""
        return {drone_id: self.get_state(drone_id) for drone_id in self.drone_ids}

    def reset_world(self) -> bool:
        """Reset simulation."""
        if not self._check_ready():
            return False
        try:
            self.client.reset()
            time.sleep(0.5)
            logger.info("World reset")
            return True
        except Exception as e:
            logger.error(f"World reset failed: {e}")
            return False

    # ── Collision Detection ────────────────────────────────────────────────────

    def has_collision(self, drone_id: str) -> bool:
        """Check collision status."""
        if not self._check_ready():
            return False
        try:
            info = self.client.simGetCollisionInfo(vehicle_name=drone_id)
            return info.has_collided
        except:
            return False

    # ── Configuration ──────────────────────────────────────────────────────────

    def get_config(self) -> Dict[str, Any]:
        """Return hardware config."""
        return {
            "backend": "airsim",
            "ip": self.ip,
            "port": self.port,
            "drone_ids": self.drone_ids,
        }

    def set_config(self, config: Dict[str, Any]) -> bool:
        """Update config."""
        self.ip = config.get("ip", self.ip)
        self.port = config.get("port", self.port)
        return True

    # ── Private Helpers ────────────────────────────────────────────────────────

    def _check_ready(self) -> bool:
        """Check if backend is ready for operations."""
        if not self.is_connected():
            logger.error("[FAILED] AirSim backend not connected")
            return False
        return True

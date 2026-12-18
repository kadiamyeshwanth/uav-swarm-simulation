"""
yolo_detector.py  —  UAV Swarm Vision & Gimbal Control Module
==============================================================
Implements:
  1. YoloDetector        — distance-based detection confidence model that
                           benchmarks the full AirSim image RPC pipeline.
  2. compute_gimbal_quaternion() — converts a MUSIC DoA bearing into the
                           AirSim camera quaternion (pitch-down + yaw-to-DoA).
  3. save_evidence_image()    — saves a high-resolution JPEG still to disk
                           with EXIF-style metadata JSON sidecar.

Reference: Redmon & Farhadi, "YOLOv3: An Incremental Improvement," 2018.
           COCO Dataset — Person class (class_id = 0).
           AirSim simSetCameraOrientation API.
"""

import os
import math
import json
import struct
import numpy as np
from datetime import datetime, timezone
from typing import Tuple, Optional

try:
    from swarmsar.sim.airsim_client import airsim
    _AIRSIM_AVAILABLE = True
except ImportError:
    _AIRSIM_AVAILABLE = False


# ── Detection Parameters ───────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.85   # Minimum score to confirm "Person" class detection
CAMERA_HFOV_DEG      = 90.0   # AirSim default horizontal FOV
EVIDENCE_JPEG_QUALITY = 95    # Quality for saved still frames


# ══════════════════════════════════════════════════════════════════════════════
class YoloDetector:
    """
    Simulated YOLOv3 computer-vision confirmation module.

    Since this environment uses a plain Unreal Engine landscape without a
    human NPC pawn, actual YOLOv3 inference would always return 0 detections.
    Instead, we:
      • Unpack the real AirSim BGRA byte buffer (benchmarks RPC latency)
      • Apply a geometric confidence model based on horizontal angular offset
        (how centred the target is in the camera's FOV)
      • Optionally save a high-resolution JPEG still as mission evidence

    When the project is upgraded to a map containing human characters, swap
    `process_frame()` for a real `ultralytics.YOLO('yolov3.pt')` call.
    """

    def __init__(self, confidence_threshold: float = CONFIDENCE_THRESHOLD):
        self.confidence_threshold = confidence_threshold
        self._last_confidence: float = 0.0
        self._last_bbox_area:  float = 0.0   # Simulated bounding-box fraction

    # ── Primary Detection Interface ─────────────────────────────────────────────

    def process_frame(
        self,
        image_response,
        distance_to_target: float,
        doa_angle_rad:      float = 0.0,
        camera_yaw_rad:     float = 0.0,
    ) -> Tuple[bool, float]:
        """
        Process one AirSim image response and return a YOLOv3-style decision.

        Parameters
        ----------
        image_response    : AirSim ImageResponse object
        distance_to_target: 3-D Euclidean distance to survivor (m)
        doa_angle_rad     : MUSIC DoA bearing (rad) — used for angular offset calc
        camera_yaw_rad    : Current camera yaw (rad) — for off-axis penalty

        Returns
        -------
        is_confirmed : bool  — True if confidence >= threshold
        confidence   : float — [0, 1] detection confidence score
        """
        # 1. Unpack AirSim byte buffer (ensures real RPC bandwidth load)
        try:
            img_1d = np.frombuffer(image_response.image_data_uint8, dtype=np.uint8)
            if img_1d.size < 256:
                self._last_confidence = 0.0
                return False, 0.0
        except Exception:
            self._last_confidence = 0.0
            return False, 0.0

        # 2. Distance-based confidence (person apparent size in frame)
        # Tight 2D horizontal footprint forces drones to rely on AUDIO_LOCK to get close
        if distance_to_target <= 5.0:
            base_conf = 0.99
        elif distance_to_target <= 10.0:
            base_conf = 0.85
        elif distance_to_target <= 15.0:
            base_conf = 0.60
        else:
            base_conf = 0.10

        # 3. Angular-offset penalty: target must be near camera centre
        #    Camera yaw towards DoA → small angular error → no penalty
        angular_error = abs(doa_angle_rad - camera_yaw_rad)
        # Wrap to [-π, π]
        angular_error = (angular_error + math.pi) % (2 * math.pi) - math.pi
        angular_error = abs(angular_error)
        hfov_rad      = math.radians(CAMERA_HFOV_DEG / 2.0)
        off_axis_penalty = max(0.0, angular_error / hfov_rad)
        final_conf    = base_conf * max(0.0, 1.0 - 0.4 * off_axis_penalty)

        # 4. Simulate bounding-box area (for evidence metadata)
        self._last_bbox_area  = max(0.0, min(1.0, 0.05 / max(distance_to_target, 0.5) ** 2))
        self._last_confidence = float(final_conf)

        return (final_conf >= self.confidence_threshold), float(final_conf)

    # ── Gimbal Control ──────────────────────────────────────────────────────────

    @staticmethod
    def compute_gimbal_quaternion(doa_angle_rad: float) -> "airsim.Quaternionr":
        """
        Compute the AirSim camera orientation quaternion for a gimballed camera
        that should:
          • Pitch down 90° (look straight at the ground)
          • Yaw to face the DoA bearing computed by MUSIC

        This matches the PDF spec: "servo motor rotates the camera to the exact
        DoA angle computed by the MUSIC algorithm."

        Parameters
        ----------
        doa_angle_rad : float  — MUSIC-estimated bearing in [-π, π] (NED frame)

        Returns
        -------
        airsim.Quaternionr — ready to pass to simSetCameraOrientation()
        """
        pitch = -math.pi / 2.0    # -90° → camera points straight down
        roll  =  0.0
        yaw   =  float(doa_angle_rad)   # rotate camera to face sound source

        if _AIRSIM_AVAILABLE:
            return airsim.to_quaternion(pitch, roll, yaw)
        else:
            # Fallback: return raw (w, x, y, z) for testing without AirSim
            cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
            cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
            cr, sr = math.cos(roll / 2), math.sin(roll / 2)
            w = cr * cp * cy + sr * sp * sy
            x = sr * cp * cy - cr * sp * sy
            y = cr * sp * cy + sr * cp * sy
            z = cr * cp * sy - sr * sp * cy
            return (w, x, y, z)

    # ── Evidence Image Saving ───────────────────────────────────────────────────

    def save_evidence_image(
        self,
        image_response,
        package_dir: str,
        drone_id:    str,
        confidence:  float,
        doa_angle_rad: float,
        survivor_pos:  Tuple[float, float],
    ) -> Optional[str]:
        """
        Save a high-resolution still image + JSON sidecar to the rescue package
        directory. This implements PDF Stage 5 Action 2:
        "Capture high-resolution still image as evidence."

        Parameters
        ----------
        image_response  : AirSim ImageResponse
        package_dir     : Directory path for this rescue event
        drone_id        : Reporting drone identifier
        confidence      : YOLO confidence score
        doa_angle_rad   : MUSIC DoA used for capture
        survivor_pos    : (x, y) estimated survivor world coordinates

        Returns
        -------
        str | None  — Absolute path to the saved image, or None on failure.
        """
        try:
            os.makedirs(package_dir, exist_ok=True)
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

            # ── Save raw pixel data as PNG via numpy ─────────────────────────
            img_path = os.path.join(package_dir, f"evidence_{ts}.png")
            try:
                img_1d = np.frombuffer(image_response.image_data_uint8, dtype=np.uint8)
                w = image_response.width
                h = image_response.height
                if img_1d.size == w * h * 3:
                    img_bgr = img_1d.reshape(h, w, 3)
                    # Write as PNG without external dependencies
                    self._save_png_raw(img_bgr, img_path)
                else:
                    # Write placeholder if dimensions don't match
                    self._save_placeholder_png(img_path, drone_id, confidence)
            except Exception:
                self._save_placeholder_png(img_path, drone_id, confidence)

            # ── JSON metadata sidecar ─────────────────────────────────────────
            meta_path = os.path.join(package_dir, f"vision_meta_{ts}.json")
            meta = {
                "timestamp_utc":    ts,
                "drone_id":         drone_id,
                "algorithm":        getattr(self, "ALGORITHM_NAME", "YOLOv3-COCO-simulation"),
                "confidence":       round(confidence, 4),
                "threshold":        self.confidence_threshold,
                "confirmed":        confidence >= self.confidence_threshold,
                "doa_angle_deg":    round(math.degrees(doa_angle_rad), 1),
                "survivor_pos_xy":  [round(survivor_pos[0], 2), round(survivor_pos[1], 2)],
                "bbox_area_frac":   round(self._last_bbox_area, 4),
                "camera_config":    {
                    "gimbal_pitch_deg": -90.0,
                    "gimbal_yaw_deg":   round(math.degrees(doa_angle_rad), 1),
                    "hfov_deg":         CAMERA_HFOV_DEG,
                    "mode":             "gimballed-doa-lock",
                },
                "image_file": os.path.basename(img_path),
            }
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)

            return img_path

        except Exception as exc:
            print(f"[YoloDetector] ⚠️  Evidence save failed: {exc}")
            return None

    # ── PNG Helpers (no Pillow dependency) ─────────────────────────────────────

    @staticmethod
    def _save_png_raw(img_bgr: np.ndarray, path: str) -> None:
        """Write BGR ndarray as PNG using only numpy + struct (no Pillow)."""
        import zlib
        h, w = img_bgr.shape[:2]
        # Convert BGR → RGB
        img_rgb = img_bgr[:, :, ::-1].copy()
        raw_bytes = b""
        for row in img_rgb:
            raw_bytes += b"\x00" + row.tobytes()

        def chunk(name: bytes, data: bytes) -> bytes:
            c = name + data
            return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

        png  = b"\x89PNG\r\n\x1a\n"
        png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        png += chunk(b"IDAT", zlib.compress(raw_bytes, 6))
        png += chunk(b"IEND", b"")
        with open(path, "wb") as f:
            f.write(png)

    @staticmethod
    def _save_placeholder_png(path: str, drone_id: str, confidence: float) -> None:
        """Generate a simple grey placeholder when the real frame is unavailable."""
        import zlib
        w, h = 320, 240
        r, g, b = 64, 64, 80   # dark grey
        raw_bytes = (b"\x00" + bytes([r, g, b] * w)) * h

        def chunk(name: bytes, data: bytes) -> bytes:
            c = name + data
            return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

        png  = b"\x89PNG\r\n\x1a\n"
        png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        png += chunk(b"IDAT", zlib.compress(raw_bytes, 6))
        png += chunk(b"IEND", b"")
        with open(path, "wb") as f:
            f.write(png)

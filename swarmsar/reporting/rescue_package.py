"""
rescue_package.py  —  Mission Evidence & Rescue Package Manager
================================================================
Implements PDF Stage 5 Actions 1–3:
  Action 1: Lock GPS coordinates of the survivor.
  Action 2: Capture high-resolution still image as evidence.
  Action 3: Transmit the complete Rescue Package
            (coordinates + image + audio snippet) to the Base Station
            via the GNN communication link.

In this implementation "transmission" writes a mission-complete bundle to
<output root>/rescue_packages/<timestamp>_<drone_id>/ — producing:

  metadata.json         — coordinates, drone, timestamps, confidence scores
  vision_meta_*.json    — YOLO evidence sidecar (from YoloDetector)
  audio_data.json       — MUSIC/GHDSS/VAD audio snippet
  evidence_*.png        — High-resolution still from gimballed camera
  RESCUE_COMPLETE.flag  — Sentinel file indicating a validated rescue

The dashboard server reads these folders to populate the Mission Log.
"""

import os
import json
import math
from datetime import datetime, timezone
from typing import Optional, Tuple, List, Dict, Any


from swarmsar import paths


# ══════════════════════════════════════════════════════════════════════════════
class RescuePackage:
    """Immutable snapshot of one confirmed rescue event."""

    def __init__(
        self,
        package_id:    str,
        drone_id:      str,
        survivor_xy:   Tuple[float, float],
        doa_angle_rad: float,
        yolo_conf:     float,
        audio_snippet: Dict[str, Any],
        step:          int,
        episode:       int,
        image_path:    Optional[str] = None,
    ):
        self.package_id    = package_id
        self.drone_id      = drone_id
        self.survivor_xy   = survivor_xy
        self.doa_angle_rad = doa_angle_rad
        self.yolo_conf     = yolo_conf
        self.audio_snippet = audio_snippet
        self.step          = step
        self.episode       = episode
        self.image_path    = image_path
        self.timestamp_utc = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "package_id":       self.package_id,
            "timestamp_utc":    self.timestamp_utc,
            "drone_id":         self.drone_id,
            "episode":          self.episode,
            "step":             self.step,
            "survivor": {
                "x_m":          round(self.survivor_xy[0], 3),
                "y_m":          round(self.survivor_xy[1], 3),
                "doa_deg":      round(math.degrees(self.doa_angle_rad), 1),
            },
            "detection": {
                "yolo_confidence":  round(self.yolo_conf, 4),
                "audio_confidence": round(self.audio_snippet.get("pipeline_confidence", 0), 4),
                "combined_mode":    "Audio-Visual Fusion",
            },
            "audio":   self.audio_snippet,
            "image":   os.path.basename(self.image_path) if self.image_path else None,
            "status":  "CONFIRMED",
        }


# ══════════════════════════════════════════════════════════════════════════════
class RescuePackageManager:
    """
    Creates, stores, and serves Rescue Package bundles.

    Usage
    -----
    rpm = RescuePackageManager()
    pkg = rpm.save_package(
        drone_id      = "Drone3",
        survivor_xy   = (12.5, -8.3),
        doa_angle_rad = 0.785,
        yolo_conf     = 0.94,
        audio_snippet = audio_sim.get_audio_snippet(),
        image_response = airsim_image_response,
        step          = 213,
        episode       = 42,
        yolo_detector = yolo_obj,
    )
    """

    def __init__(self, packages_root: Optional[str] = None):
        self.packages_root = str(packages_root or paths.rescue_packages_dir())
        os.makedirs(self.packages_root, exist_ok=True)
        self._packages: List[RescuePackage] = []
        print(f"[RescuePM] Package store: {self.packages_root}")

    # ── Public API ─────────────────────────────────────────────────────────────

    def save_package(
        self,
        drone_id:      str,
        survivor_xy:   Tuple[float, float],
        doa_angle_rad: float,
        yolo_conf:     float,
        audio_snippet: Dict[str, Any],
        step:          int,
        episode:       int,
        image_response = None,
        yolo_detector  = None,
    ) -> RescuePackage:
        """
        Create a timestamped rescue package folder, save all evidence files,
        and return the RescuePackage object.

        Parameters
        ----------
        drone_id       : Drone that made the detection (e.g. "Drone2")
        survivor_xy    : (x, y) world coordinates of confirmed survivor
        doa_angle_rad  : MUSIC DoA bearing at time of confirmation
        yolo_conf      : YOLOv3 confidence score [0–1]
        audio_snippet  : Dict from AudioSimulator.get_audio_snippet()
        step           : Simulation step counter
        episode        : Training episode number
        image_response : AirSim ImageResponse (optional)
        yolo_detector  : YoloDetector instance (optional, for image saving)

        Returns
        -------
        RescuePackage
        """
        ts         = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        pkg_id     = f"{ts}_{drone_id}_ep{episode:04d}_s{step:04d}"
        pkg_dir    = os.path.join(self.packages_root, pkg_id)
        os.makedirs(pkg_dir, exist_ok=True)

        # ── Save evidence image (if AirSim data + detector provided) ──────
        img_path = None
        if image_response is not None and yolo_detector is not None:
            img_path = yolo_detector.save_evidence_image(
                image_response = image_response,
                package_dir    = pkg_dir,
                drone_id       = drone_id,
                confidence     = yolo_conf,
                doa_angle_rad  = doa_angle_rad,
                survivor_pos   = survivor_xy,
            )

        # ── Build package object ───────────────────────────────────────────
        pkg = RescuePackage(
            package_id    = pkg_id,
            drone_id      = drone_id,
            survivor_xy   = survivor_xy,
            doa_angle_rad = doa_angle_rad,
            yolo_conf     = yolo_conf,
            audio_snippet = audio_snippet,
            step          = step,
            episode       = episode,
            image_path    = img_path,
        )

        # ── Write metadata.json (main manifest) ───────────────────────────
        meta_path = os.path.join(pkg_dir, "metadata.json")
        with open(meta_path, "w") as f:
            json.dump(pkg.to_dict(), f, indent=2)

        # ── Write audio_data.json sidecar ─────────────────────────────────
        audio_path = os.path.join(pkg_dir, "audio_data.json")
        with open(audio_path, "w") as f:
            json.dump({
                "note": "HARK-MUSIC-GHDSS-VAD pipeline output",
                **audio_snippet
            }, f, indent=2)

        # ── Write RESCUE_COMPLETE sentinel file ───────────────────────────
        flag_path = os.path.join(pkg_dir, "RESCUE_COMPLETE.flag")
        with open(flag_path, "w") as f:
            f.write(f"Confirmed: {pkg.timestamp_utc}\n")
            f.write(f"Drone:     {drone_id}\n")
            f.write(f"Location:  X={survivor_xy[0]:.2f}m, Y={survivor_xy[1]:.2f}m\n")
            f.write(f"YOLO:      {yolo_conf:.3f}\n")
            f.write(f"Audio SNR: {audio_snippet.get('snr_db', 'N/A')} dB\n")

        self._packages.append(pkg)
        self._log_transmission(pkg)
        print(f"[RescuePM] ✅ Package saved → {pkg_id}")
        return pkg

    def list_packages(self, limit: int = 20) -> List[Dict[str, Any]]:
        """
        Return metadata dicts for the most recent rescue packages.
        Reads from disk, so reflects packages from previous sessions too.
        """
        packages = []
        if not os.path.isdir(self.packages_root):
            return []

        dirs = sorted(
            [d for d in os.listdir(self.packages_root)
             if os.path.isdir(os.path.join(self.packages_root, d))],
            reverse=True
        )[:limit]

        for d in dirs:
            meta_path = os.path.join(self.packages_root, d, "metadata.json")
            if os.path.exists(meta_path):
                try:
                    with open(meta_path) as f:
                        packages.append(json.load(f))
                except Exception:
                    pass
        return packages

    def get_summary_stats(self) -> Dict[str, Any]:
        """Return aggregate mission statistics for the dashboard."""
        pkgs  = self.list_packages(limit=1000)
        total = len(pkgs)
        if total == 0:
            return {"total_rescues": 0, "avg_yolo_conf": 0, "avg_snr_db": 0,
                    "drones_active": [], "latest_rescue": None}

        yolo_confs = [p.get("detection", {}).get("yolo_confidence", 0) for p in pkgs]
        snr_vals   = [p.get("audio", {}).get("snr_db", 0) for p in pkgs]
        drones     = list({p.get("drone_id") for p in pkgs})
        latest     = pkgs[0] if pkgs else None

        return {
            "total_rescues":  total,
            "avg_yolo_conf":  round(sum(yolo_confs) / max(total, 1), 3),
            "avg_snr_db":     round(sum(snr_vals) / max(total, 1), 2),
            "drones_active":  sorted(drones),
            "latest_rescue":  latest,
        }

    # ── Private Helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _log_transmission(pkg: RescuePackage) -> None:
        """
        Simulate GNN communication link transmission to base station.
        In a deployed system this would broadcast over MAVLink / ROS topic.
        Here we log the event to the console and to a base-station log file.
        """
        log_dir  = str(paths.base_station_log_path())
        record   = {
            "event":      "RESCUE_TRANSMITTED",
            "package_id": pkg.package_id,
            "drone":      pkg.drone_id,
            "timestamp":  pkg.timestamp_utc,
            "location":   pkg.survivor_xy,
            "confidence": {"yolo": round(pkg.yolo_conf, 4)},
        }
        try:
            with open(log_dir, "a") as f:
                f.write(json.dumps(record) + "\n")
        except Exception:
            pass

        print(
            f"\n{'█' * 55}\n"
            f"  📡 [BASE STATION] RESCUE PACKAGE RECEIVED\n"
            f"  Drone     : {pkg.drone_id}\n"
            f"  Location  : X={pkg.survivor_xy[0]:.1f}m, Y={pkg.survivor_xy[1]:.1f}m\n"
            f"  YOLO Conf : {pkg.yolo_conf:.1%}\n"
            f"  Audio SNR : {pkg.audio_snippet.get('snr_db', 'N/A')} dB\n"
            f"  DoA Angle : {math.degrees(pkg.doa_angle_rad):.1f}°\n"
            f"  Package   : {pkg.package_id}\n"
            f"{'█' * 55}\n"
        )

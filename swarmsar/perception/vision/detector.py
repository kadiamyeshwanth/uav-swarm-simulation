"""Real person detection on AirSim Scene images with a pretrained YOLOv8n.

Two layers:

* :class:`PersonDetector` — thin wrapper around ``ultralytics.YOLO`` that takes
  an ``HxWx3`` RGB numpy image and returns COCO "person" boxes. Loads lazily;
  ``available`` is False (and ``detect`` returns ``[]``) when ultralytics or the
  weights are missing, so nothing crashes on a machine without them.
* :class:`YoloDetector` — drop-in replacement for the placeholder detector used
  by ``swarmsar.env.disaster_env`` (same ``process_frame`` signature, gimbal
  helper and evidence saving). ``backend="yolo"`` runs the real network on the
  frame; ``backend="simulated"`` keeps the old distance-based confidence model
  (needed by the fake-simulator tests, whose frames are blank); ``"auto"`` picks
  YOLO when it can be loaded and the simulated model otherwise.

Weights default to ``<repo>/weights/yolov8n.pt`` (git-ignored). They are not
downloaded automatically unless ``allow_download=True``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np

from swarmsar.paths import WEIGHTS_DIR
from swarmsar.perception.vision.boxes import Box, response_to_rgb
from swarmsar.perception.vision.simulated_detector import YoloDetector as _SimulatedDetector

logger = logging.getLogger(__name__)

PERSON_CLASS_ID = 0                       # COCO "person"
DEFAULT_WEIGHTS = WEIGHTS_DIR / "yolov8n.pt"


class PersonDetector:
    """Pretrained YOLO person detector on numpy RGB images."""

    def __init__(
        self,
        weights: Union[str, Path, None] = None,
        conf: float = 0.25,
        iou: float = 0.7,
        device: str = "auto",
        imgsz: int = 640,
        allow_download: bool = False,
    ):
        self.weights = Path(weights) if weights is not None else DEFAULT_WEIGHTS
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.allow_download = allow_download
        self.device = device
        self._model = None
        self._load_error: Optional[str] = None
        self._tried = False

    # ── loading ────────────────────────────────────────────────────────────────
    def _load(self) -> None:
        self._tried = True
        try:
            from ultralytics import YOLO
        except Exception as exc:   # ImportError, or a broken torch install
            self._load_error = f"ultralytics not importable: {exc}"
            logger.warning("[PersonDetector] %s", self._load_error)
            return
        source = str(self.weights)
        if not self.weights.exists():
            if not self.allow_download:
                self._load_error = f"weights not found: {self.weights}"
                logger.warning("[PersonDetector] %s", self._load_error)
                return
            source = self.weights.name   # ultralytics fetches official weights by name
        try:
            model = YOLO(source)
            if self.device == "auto":
                import torch
                self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
            self._model = model
        except Exception as exc:
            self._load_error = f"failed to load {source}: {exc}"
            logger.warning("[PersonDetector] %s", self._load_error)

    @property
    def available(self) -> bool:
        if not self._tried:
            self._load()
        return self._model is not None

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    # ── inference ──────────────────────────────────────────────────────────────
    def detect(self, rgb: np.ndarray, conf: Optional[float] = None) -> List[Box]:
        """Person boxes (``label=0``, ``score``=confidence), highest score first."""
        if rgb is None or not self.available:
            return []
        img = np.asarray(rgb)
        if img.ndim != 3 or img.shape[2] < 3 or img.size == 0:
            return []
        bgr = np.ascontiguousarray(img[:, :, 2::-1])   # ultralytics treats ndarrays as BGR
        results = self._model.predict(
            source=bgr, conf=self.conf if conf is None else conf, iou=self.iou,
            classes=[PERSON_CLASS_ID], imgsz=self.imgsz, device=self.device, verbose=False,
        )
        if not results:
            return []
        data = results[0].boxes.data.cpu().numpy()   # [x1, y1, x2, y2, conf, cls]
        boxes = [Box(float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), int(r[5]))
                 for r in data if int(r[5]) == PERSON_CLASS_ID]
        boxes.sort(key=lambda b: b.score, reverse=True)
        return boxes


class YoloDetector(_SimulatedDetector):
    """Visual confirmation detector with the interface ``DisasterEnv`` uses.

    ``process_frame(image_response, distance_to_target, doa_angle_rad, camera_yaw_rad)``
    returns ``(confirmed, confidence)``. With the YOLO backend, ``confidence`` is
    the best person score in the frame and the distance/angle arguments are
    ignored; ``last_detections`` holds all person boxes of the last frame.
    """

    def __init__(
        self,
        confidence_threshold: Optional[float] = None,
        backend: str = "auto",
        weights: Union[str, Path, None] = None,
        device: str = "auto",
        detector: Optional[PersonDetector] = None,
    ):
        if backend not in ("auto", "yolo", "simulated"):
            raise ValueError(f"backend must be 'auto', 'yolo' or 'simulated', got {backend!r}")
        self.person_detector = detector or PersonDetector(weights=weights, device=device)
        if backend == "auto":
            backend = "yolo" if self.person_detector.available else "simulated"
            if backend == "simulated":
                logger.warning("[YoloDetector] YOLO unavailable (%s); using the simulated "
                               "distance-based model", self.person_detector.load_error)
        elif backend == "yolo" and not self.person_detector.available:
            raise RuntimeError(f"YOLO backend requested but unavailable: "
                               f"{self.person_detector.load_error}")
        self.backend = backend
        if confidence_threshold is None:
            confidence_threshold = 0.5 if backend == "yolo" else 0.85
        super().__init__(confidence_threshold=confidence_threshold)
        self.ALGORITHM_NAME = ("YOLOv8n-COCO-person" if backend == "yolo"
                               else "distance-model-simulation")
        self.last_detections: List[Box] = []

    def detect(self, rgb: np.ndarray, conf: Optional[float] = None) -> List[Box]:
        """Person boxes in an RGB image (YOLO backend only; ``[]`` otherwise)."""
        if self.backend != "yolo":
            return []
        return self.person_detector.detect(rgb, conf=conf)

    def process_frame(
        self,
        image_response,
        distance_to_target: float = float("inf"),
        doa_angle_rad: float = 0.0,
        camera_yaw_rad: float = 0.0,
    ) -> Tuple[bool, float]:
        if self.backend != "yolo":
            return super().process_frame(image_response, distance_to_target,
                                         doa_angle_rad, camera_yaw_rad)
        rgb = response_to_rgb(image_response)
        self.last_detections = self.detect(rgb) if rgb is not None else []
        if not self.last_detections:
            self._last_confidence, self._last_bbox_area = 0.0, 0.0
            return False, 0.0
        best = self.last_detections[0]
        self._last_confidence = best.score
        self._last_bbox_area = best.area / float(rgb.shape[0] * rgb.shape[1])
        return best.score >= self.confidence_threshold, best.score

"""Shared box type and AirSim image decoding for the vision modules.

Boxes are axis-aligned, in pixel coordinates, ``(x1, y1, x2, y2)`` with
``x2``/``y2`` *exclusive* (a box covering only pixel (0, 0) is ``(0, 0, 1, 1)``),
which matches the continuous coordinates YOLO returns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float = 1.0      # detector confidence; 1.0 for ground truth
    label: int = 0          # COCO class id for detections, victim segmentation id for GT

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    @property
    def centre(self) -> tuple[float, float]:
        return (0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2))

    def as_xyxy(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two boxes (0 when they do not overlap)."""
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def response_to_rgb(image_response) -> Optional[np.ndarray]:
    """Decode an AirSim ``ImageResponse`` into an ``HxWx3`` uint8 RGB array.

    Handles uncompressed responses (AirSim 1.8.1 returns 3-channel BGR; older
    builds return BGRA) and compressed PNG responses. Returns ``None`` when the
    buffer is empty or does not match the reported size.
    """
    data = getattr(image_response, "image_data_uint8", None)
    if data is None or len(data) == 0:
        return None
    buf = np.frombuffer(data, dtype=np.uint8)
    h = int(getattr(image_response, "height", 0) or 0)
    w = int(getattr(image_response, "width", 0) or 0)
    if getattr(image_response, "compress", False) or (h * w and buf.size not in (h * w * 3, h * w * 4)):
        import cv2

        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)   # BGR
        return None if img is None else img[:, :, ::-1].copy()
    if h * w == 0:
        return None
    channels = buf.size // (h * w)
    if channels not in (3, 4):
        return None
    img = buf.reshape(h, w, channels)[:, :, :3]
    return img[:, :, ::-1].copy()   # BGR -> RGB

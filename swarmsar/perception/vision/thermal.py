"""Hot-blob detector for AirSim infrared images (``ImageType.Infrared`` = 7).

AirSim's infrared image is a greyscale rendering in which each mesh's
brightness comes from its segmentation ID, so victims tagged with a "hot" ID
show up as bright blobs on a dark background. Detection is: threshold, then
8-connected components, then drop blobs that are too small.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Union

import cv2
import numpy as np

from swarmsar.perception.vision.boxes import Box


@dataclass(frozen=True)
class ThermalBlob:
    box: Box                       # pixel box; score = mean intensity / 255
    centroid: tuple[float, float]  # (u, v) pixel centroid
    area: int                      # pixels
    mean_intensity: float          # 0..255


def to_gray(ir: np.ndarray) -> np.ndarray:
    """``HxW`` or ``HxWxC`` image → ``HxW`` uint8 (max over channels, so any hot channel counts)."""
    img = np.asarray(ir)
    if img.ndim == 3:
        img = img[:, :, :3].max(axis=2)
    if img.ndim != 2:
        raise ValueError(f"expected HxW or HxWxC image, got shape {np.asarray(ir).shape}")
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def detect_hot_blobs(
    ir: np.ndarray,
    threshold: Union[int, str, None] = 200,
    min_area: int = 20,
    max_blobs: Optional[int] = None,
) -> List[ThermalBlob]:
    """Find bright blobs in an infrared image.

    Parameters
    ----------
    ir        : infrared image (``HxW`` or ``HxWx3``, uint8).
    threshold : pixels ``>= threshold`` are hot. ``"otsu"`` picks it per image
                (only sensible when something hot is actually in view).
    min_area  : blobs with fewer pixels are discarded as noise.
    max_blobs : keep only the N largest blobs (None = all).

    Returns blobs sorted by area, largest first.
    """
    gray = to_gray(ir)
    if threshold == "otsu":
        t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = int(t) + 1
    else:
        thr = int(threshold if threshold is not None else 200)
    mask = (gray >= thr).astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    blobs: List[ThermalBlob] = []
    for i in range(1, n):   # 0 is the background component
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < min_area:
            continue
        mean = float(gray[labels == i].mean())
        blobs.append(ThermalBlob(
            box=Box(float(x), float(y), float(x + w), float(y + h), score=mean / 255.0, label=0),
            centroid=(float(centroids[i][0]), float(centroids[i][1])),
            area=area,
            mean_intensity=mean,
        ))
    blobs.sort(key=lambda b: b.area, reverse=True)
    return blobs[:max_blobs] if max_blobs else blobs

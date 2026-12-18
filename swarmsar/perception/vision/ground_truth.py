"""Ground-truth victim boxes from AirSim segmentation images.

The settings written by ``unreal/settings/make_settings.py`` start every mesh
at segmentation ID 0; the simulation then gives each victim its own ID with
``simSetSegmentationObjectID``. AirSim renders each ID as a fixed colour
(its segmentation palette), so a victim's pixels are exactly the pixels of its
colour, and its ground-truth box is the bounding box of those pixels.

Note: AirSim's uncompressed responses are BGR. Pass RGB (e.g. the output of
:func:`swarmsar.perception.vision.boxes.response_to_rgb`, or a PNG read with
an RGB loader) together with an RGB colour map.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence

import numpy as np

from swarmsar.perception.vision.boxes import Box


def segmentation_to_boxes(
    seg_rgb: np.ndarray,
    id_color_map: Mapping[int, Sequence[int]],
    min_pixels: int = 20,
    tolerance: int = 0,
) -> List[Box]:
    """One ground-truth box per victim visible in a segmentation image.

    Parameters
    ----------
    seg_rgb      : ``HxWx3`` uint8 segmentation image, RGB order.
    id_color_map : ``{segmentation_id: (r, g, b)}`` for the victim IDs only
                   (ID 0, the background, must not be included).
    min_pixels   : victims with fewer visible pixels are ignored (too small or
                   almost fully occluded to be fairly detectable).
    tolerance    : max per-channel difference still counted as a match
                   (0 = exact colour; raise it if the images were resampled).

    Returns boxes sorted by segmentation ID; ``Box.label`` is the ID and
    ``Box.score`` is 1.0. Pixel extents are exclusive at the high end.
    """
    seg = np.asarray(seg_rgb)
    if seg.ndim != 3 or seg.shape[2] < 3:
        raise ValueError(f"expected an HxWx3 image, got shape {seg.shape}")
    seg = seg[:, :, :3].astype(np.int16)
    boxes: List[Box] = []
    for seg_id in sorted(id_color_map):
        colour = np.asarray(id_color_map[seg_id], dtype=np.int16)[:3]
        mask = np.all(np.abs(seg - colour) <= tolerance, axis=2)
        if int(mask.sum()) < min_pixels:
            continue
        rows = np.flatnonzero(mask.any(axis=1))
        cols = np.flatnonzero(mask.any(axis=0))
        boxes.append(Box(float(cols[0]), float(rows[0]), float(cols[-1] + 1), float(rows[-1] + 1),
                         score=1.0, label=int(seg_id)))
    return boxes


def parse_id_color_map(raw: Mapping) -> Dict[int, tuple]:
    """Normalise a JSON-loaded ``{"12": [r, g, b], ...}`` map to ``{12: (r, g, b)}``."""
    return {int(k): tuple(int(c) for c in v[:3]) for k, v in raw.items()}

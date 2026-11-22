"""On-disk format for vision evaluation samples, and a synthetic fixture.

A dataset folder holds, per frame ``<stem>``:

    <stem>_scene.png   RGB scene image            (AirSim ImageType.Scene)
    <stem>_seg.png     RGB segmentation image     (ImageType.Segmentation)
    <stem>_ir.png      infrared image, optional   (ImageType.Infrared)

plus one ``id_color_map.json`` = ``{"<victim segmentation id>": [r, g, b], ...}``
(only victim IDs; background ID 0 excluded). A per-frame ``<stem>_meta.json``
with its own ``"id_color_map"`` key overrides the folder map for that frame.

PNGs are written/read with OpenCV, converting so the arrays in Python are RGB.
Use :func:`save_sample` from the capture script so the colour order is right.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from swarmsar.perception.vision.ground_truth import parse_id_color_map

PathLike = Union[str, Path]


@dataclass
class Sample:
    stem: str
    scene: np.ndarray                  # HxWx3 RGB
    seg: np.ndarray                    # HxWx3 RGB
    ir: Optional[np.ndarray]           # HxW (or HxWx3) uint8, or None
    id_color_map: Dict[int, Tuple[int, int, int]]
    meta: dict = field(default_factory=dict)


def _write_rgb(path: Path, img: np.ndarray) -> None:
    img = np.asarray(img, dtype=np.uint8)
    if img.ndim == 3:
        img = img[:, :, 2::-1]
    if not cv2.imwrite(str(path), np.ascontiguousarray(img)):
        raise OSError(f"could not write {path}")


def _read_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"could not read {path}")
    return img[:, :, ::-1].copy()


def save_sample(
    folder: PathLike,
    stem: str,
    scene_rgb: np.ndarray,
    seg_rgb: np.ndarray,
    ir: Optional[np.ndarray] = None,
    meta: Optional[dict] = None,
) -> None:
    """Write one frame (scene/seg/optional IR, optional meta JSON) into ``folder``."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    _write_rgb(folder / f"{stem}_scene.png", scene_rgb)
    _write_rgb(folder / f"{stem}_seg.png", seg_rgb)
    if ir is not None:
        _write_rgb(folder / f"{stem}_ir.png", ir)
    if meta:
        (folder / f"{stem}_meta.json").write_text(json.dumps(meta, indent=2))


def save_id_color_map(folder: PathLike, id_color_map: Mapping[int, Sequence[int]]) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "id_color_map.json").write_text(
        json.dumps({str(k): [int(c) for c in v[:3]] for k, v in id_color_map.items()}, indent=2))


BACKGROUND_RGB = (0, 0, 0)   # segmentation colour of ID 0 (every untagged mesh)


def iter_samples(folder: PathLike, id_color_map: Optional[Mapping] = None) -> Iterator[Sample]:
    """Yield every complete (scene + seg) frame in ``folder``, sorted by stem.

    ``id_color_map`` (if given) overrides both the folder map and per-frame meta maps.
    A victim colour equal to the background colour is rejected: it would turn the whole
    background into one giant "victim" box (seen in a capture that recorded the colour
    from a stale segmentation frame).
    """
    folder = Path(folder)
    override = parse_id_color_map(id_color_map) if id_color_map else None
    map_path = folder / "id_color_map.json"
    folder_map = parse_id_color_map(json.loads(map_path.read_text())) if map_path.exists() else {}
    for scene_path in sorted(folder.glob("*_scene.png")):
        stem = scene_path.name[: -len("_scene.png")]
        seg_path = folder / f"{stem}_seg.png"
        if not seg_path.exists():
            continue
        ir_path = folder / f"{stem}_ir.png"
        meta_path = folder / f"{stem}_meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        if override is not None:
            cmap = override
        else:
            cmap = parse_id_color_map(meta["id_color_map"]) if "id_color_map" in meta else folder_map
        if not cmap:
            raise ValueError(f"no id_color_map for frame {stem} in {folder}")
        bad = [k for k, v in cmap.items() if tuple(v) == BACKGROUND_RGB]
        if bad:
            raise ValueError(f"frame {stem} in {folder}: victim ID(s) {bad} mapped to the background "
                             f"colour {BACKGROUND_RGB}; fix the capture's id_color_map or pass an override")
        ir = None
        if ir_path.exists():
            ir = cv2.imread(str(ir_path), cv2.IMREAD_GRAYSCALE)
            if ir is not None and ir.ndim == 3:   # some OpenCV builds return HxWx1
                ir = ir[:, :, 0]
        yield Sample(stem, _read_rgb(scene_path), _read_rgb(seg_path), ir, cmap, meta)


# ── synthetic fixture ─────────────────────────────────────────────────────────
FIXTURE_COLOURS = {1: (255, 0, 0), 2: (0, 255, 0), 3: (0, 0, 255)}


def make_synthetic_fixture(folder: PathLike, n_frames: int = 4, size=(160, 120), seed: int = 0) -> Path:
    """Write a tiny dataset with known victims, for running the eval without a simulator.

    Each frame has 0–3 rectangular "victims" (segmentation colour per ID), a noisy
    grey scene with darker figures at the victim spots, and an IR image where the
    victims are hot (230) on a cool (40) background plus one small hot speck that a
    sensible ``min_area`` must reject. Frame 0 always has no victims.
    """
    folder = Path(folder)
    rng = np.random.default_rng(seed)
    w, h = size
    save_id_color_map(folder, FIXTURE_COLOURS)
    for f in range(n_frames):
        scene = rng.integers(90, 160, size=(h, w, 3), dtype=np.uint8)
        seg = np.zeros((h, w, 3), dtype=np.uint8)
        ir = np.full((h, w), 40, dtype=np.uint8)
        n_victims = 0 if f == 0 else int(rng.integers(1, 4))
        ids = rng.choice(sorted(FIXTURE_COLOURS), size=n_victims, replace=False)
        for k, vid in enumerate(sorted(ids)):
            bw, bh = int(rng.integers(10, 20)), int(rng.integers(18, 30))
            x0 = 5 + k * (w // 3) + int(rng.integers(0, max(1, w // 3 - bw - 10)))
            y0 = int(rng.integers(5, h - bh - 5))
            seg[y0:y0 + bh, x0:x0 + bw] = FIXTURE_COLOURS[int(vid)]
            scene[y0:y0 + bh, x0:x0 + bw] = (60, 40, 30)
            ir[y0:y0 + bh, x0:x0 + bw] = 230
        ir[h - 4:h - 2, w - 4:w - 2] = 250   # 4-pixel hot speck (noise)
        save_sample(folder, f"frame{f:03d}", scene, seg, ir)
    return folder

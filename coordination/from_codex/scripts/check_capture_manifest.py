"""Check a finished SwarmSAR scenario capture before offline scoring.

Usage: python scripts/check_capture_manifest.py /path/to/forest --scenario forest

Checks completeness and internal consistency. Does not open image pixels,
contact AirSim, write files, or establish that frames are fresh or aligned.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from math import isfinite
from pathlib import Path


_COLUMNS = {"frame", "scene", "distance_m", "victim_px", "victim_px_unblocked"}
_IMAGE_SUFFIXES = ("_scene.png", "_seg.png", "_ir.png")


@dataclass
class CaptureAudit:
    scenes: int
    frames: int
    zero_visible_frames: int
    scenes_outside_occlusion_target: int
    errors: list[str]


def _number(value) -> float:
    result = float(value)
    if not isfinite(result) or result < 0:
        raise ValueError("expected a finite nonnegative value")
    return result


def _count(value) -> int:
    result = _number(value)
    if not result.is_integer():
        raise ValueError("expected an integer count")
    return int(result)


def _json_object(path: Path) -> dict:
    result = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(result, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return result


def _coherent_row(stem, row, folder, scenario) -> tuple[int, float, int]:
    meta = _json_object(folder / f"{stem}_meta.json")
    scene = _count(row["scene"])
    target = _number(meta["distance_target_m"])
    visible = _count(row["victim_px"])
    if meta["scenario"] != scenario or _count(meta["episode"]) != scene:
        raise ValueError("scenario or scene disagrees with frame metadata")
    if stem != f"{scenario}_e{scene:02d}_d{int(target):02d}":
        raise ValueError("stem disagrees with scene and requested distance")
    if _number(meta["distance_m"]) != _number(row["distance_m"]):
        raise ValueError("measured distance disagrees with frame metadata")
    if visible != _count(meta["victim_px"]):
        raise ValueError("visible pixel count disagrees with frame metadata")
    if _count(row["victim_px_unblocked"]) != _count(meta["victim_px_without_pool_trees"]):
        raise ValueError("unblocked pixel count disagrees with frame metadata")
    colours = meta["id_color_map"]
    victim_id = str(_count(meta["victim_seg_id"]))
    colour = colours.get(victim_id) if isinstance(colours, dict) else None
    if (not isinstance(colour, list) or len(colour) != 3 or colour == [0, 0, 0]
            or any(type(channel) is not int or not 0 <= channel <= 255 for channel in colour)):
        raise ValueError("missing or invalid victim palette; background is not a victim colour")
    return scene, target, visible


def audit(folder: Path, scenario: str) -> CaptureAudit:
    """Audit one directory produced by capture_scenario_frames.py."""
    errors: list[str] = []
    try:
        info = _json_object(folder / "capture_info.json")
        if info["scenario"] != scenario:
            raise ValueError("capture_info.json describes a different scenario")
        scene_ids = [_count(scene["episode"]) for scene in info["scenes"]]
        if not scene_ids or set(scene_ids) != set(range(len(scene_ids))):
            raise ValueError("capture_info.json needs unique contiguous scene IDs starting at zero")
        distances = [_number(distance) for distance in info["distances_m"]]
        if not distances or len({int(distance) for distance in distances}) != len(distances):
            raise ValueError("capture targets are empty or collide under the integer filename format")
        expected = {(scene, distance) for scene in scene_ids for distance in distances}
        if _count(info["frames"]) != len(expected):
            raise ValueError("capture_info.json frame count disagrees with scene and distance grid")
        out_of_range = sum(scene.get("in_range") is False for scene in info["scenes"])
        if not _json_object(folder / "id_color_map.json"):
            raise ValueError("id_color_map.json is empty")
        with (folder / "frames.csv").open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            missing = _COLUMNS.difference(reader.fieldnames or ())
            if missing:
                raise ValueError(f"frames.csv is missing {', '.join(sorted(missing))}")
            rows = list(reader)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return CaptureAudit(0, 0, 0, 0, [str(exc)])

    if len(rows) != len(expected):
        errors.append(f"frames.csv has {len(rows)} rows, expected {len(expected)}")
    frame_counts = Counter(row["frame"] for row in rows)
    duplicated = [stem for stem, count in frame_counts.items() if count > 1]
    for stem in duplicated:
        errors.append(f"duplicate frame '{stem}' in frames.csv")
    seen: set[tuple[int, float]] = set()
    zero_visible = 0
    for row in rows:
        stem = row["frame"]
        if not stem or Path(stem).name != stem or ":" in stem or stem in (".", ".."):
            errors.append(f"invalid frame stem: {stem!r}")
            continue
        try:
            scene, distance, visible = _coherent_row(stem, row, folder, scenario)
            seen.add((scene, distance))
            zero_visible += visible == 0
        except (OSError, KeyError, TypeError, ValueError) as exc:
            errors.append(f"{stem}: {exc}")
        for suffix in _IMAGE_SUFFIXES:
            image = folder / (stem + suffix)
            try:
                present = image.is_file() and image.stat().st_size > 0
            except OSError as exc:
                errors.append(f"{image.name}: {exc}")
            else:
                if not present:
                    errors.append(f"{image.name}: missing or empty")
    if expected - seen:
        errors.append(f"{len(expected - seen)} expected scene/distance pairs have no coherent row")
    if seen - expected:
        errors.append(f"{len(seen - expected)} scene/distance pairs are outside the declared grid")
    for suffix in (*_IMAGE_SUFFIXES, "_meta.json"):
        extra = sorted(path.name for path in folder.glob(f"*{suffix}") if path.name[:-len(suffix)] not in frame_counts)
        if extra:
            errors.append(f"{len(extra)} unlisted {suffix} files (first: {extra[0]})")

    return CaptureAudit(len(scene_ids), len(rows), zero_visible, out_of_range, errors)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--scenario", help="scenario name; defaults to folder basename")
    args = parser.parse_args(argv)
    result = audit(args.folder, args.scenario or args.folder.name)
    print(f"{result.scenes} declared scenes, {result.frames} manifest rows")
    if result.errors:
        for issue in result.errors[:20]:
            print(f"ERROR: {issue}")
        if len(result.errors) > 20:
            print(f"... {len(result.errors) - 20} more manifest errors")
        return 1
    print(f"Complete as listed. Zero-visible frames: {result.zero_visible_frames}. "
          f"Scenes outside requested occlusion: {result.scenes_outside_occlusion_target}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

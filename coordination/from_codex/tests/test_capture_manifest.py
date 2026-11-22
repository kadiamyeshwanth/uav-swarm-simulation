"""Targeted fixtures for incomplete and stale scenario capture folders."""

import csv
import json

from scripts.check_capture_manifest import audit


def _capture(folder):
    (folder / "capture_info.json").write_text(json.dumps({
        "scenario": "forest",
        "scenes": [{"episode": 0, "in_range": False}],
        "distances_m": [10, 20],
        "frames": 2,
    }))
    colours = {"200": [11, 22, 33]}
    (folder / "id_color_map.json").write_text(json.dumps(colours))
    rows = []
    for target, measured, visible in ((10, 10.12, 0), (20, 20.13, 18)):
        stem = f"forest_e00_d{target:02d}"
        rows.append({
            "frame": stem, "scene": 0, "distance_m": measured,
            "victim_px": visible, "victim_px_unblocked": 30,
        })
        (folder / f"{stem}_meta.json").write_text(json.dumps({
            "scenario": "forest", "episode": 0, "distance_m": measured,
            "distance_target_m": target, "victim_px": visible,
            "victim_px_without_pool_trees": 30, "victim_seg_id": 200,
            "id_color_map": colours,
        }))
        for kind in ("scene", "seg", "ir"):
            (folder / f"{stem}_{kind}.png").write_bytes(b"nonempty fixture")
    with (folder / "frames.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_retains_hidden_frames_and_distinguishes_requested_distance(tmp_path):
    _capture(tmp_path)
    result = audit(tmp_path, "forest")
    assert result.errors == []
    assert result.scenes == 1 and result.frames == 2
    assert result.zero_visible_frames == result.scenes_outside_occlusion_target == 1


def test_missing_image_and_leftover_old_scene_fail(tmp_path):
    _capture(tmp_path)
    (tmp_path / "forest_e00_d10_seg.png").unlink()
    (tmp_path / "forest_e03_d10_scene.png").write_bytes(b"leftover")
    errors = audit(tmp_path, "forest").errors
    assert any("forest_e00_d10_seg.png: missing or empty" in error for error in errors)
    assert any("unlisted _scene.png" in error for error in errors)


def test_partial_capture_with_no_final_manifest_fails(tmp_path):
    (tmp_path / "forest_e00_d10_scene.png").write_bytes(b"partial")
    assert any("capture_info.json" in error for error in audit(tmp_path, "forest").errors)

"""Tests for swarmsar.perception.vision (GT boxes, thermal blobs, metrics, detector, eval script)."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from swarmsar.perception.vision import (
    Box,
    PersonDetector,
    YoloDetector,
    detect_hot_blobs,
    iou,
    response_to_rgb,
    segmentation_to_boxes,
)
from swarmsar.perception.vision.dataset import iter_samples, make_synthetic_fixture
from swarmsar.perception.vision.metrics import average_precision, evaluate


# ── boxes / decoding ──────────────────────────────────────────────────────────
def test_iou_basic():
    a = Box(0, 0, 10, 10)
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, Box(5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert iou(a, Box(20, 20, 30, 30)) == 0.0


def test_response_to_rgb_uncompressed_bgr():
    bgr = np.zeros((4, 5, 3), np.uint8)
    bgr[..., 0] = 200   # blue in BGR
    resp = SimpleNamespace(image_data_uint8=bgr.tobytes(), width=5, height=4, compress=False)
    rgb = response_to_rgb(resp)
    assert rgb.shape == (4, 5, 3) and rgb[0, 0, 2] == 200 and rgb[0, 0, 0] == 0


def test_response_to_rgb_bgra_and_empty():
    bgra = np.zeros((2, 3, 4), np.uint8)
    bgra[..., 2] = 99   # red
    resp = SimpleNamespace(image_data_uint8=bgra.tobytes(), width=3, height=2)
    assert response_to_rgb(resp)[0, 0, 0] == 99
    assert response_to_rgb(SimpleNamespace(image_data_uint8=b"", width=0, height=0)) is None


# ── ground truth ──────────────────────────────────────────────────────────────
def test_segmentation_to_boxes_one_box_per_id():
    seg = np.zeros((50, 60, 3), np.uint8)
    seg[10:20, 5:15] = (255, 0, 0)
    seg[30:45, 40:42] = (0, 255, 0)
    seg[30:45, 50:55] = (0, 255, 0)          # same victim split by occlusion → one box
    seg[0:2, 0:2] = (0, 0, 255)              # 4 px, below min_pixels
    boxes = segmentation_to_boxes(seg, {1: (255, 0, 0), 2: (0, 255, 0), 3: (0, 0, 255)}, min_pixels=20)
    assert [b.label for b in boxes] == [1, 2]
    assert boxes[0].as_xyxy() == (5, 10, 15, 20)
    assert boxes[1].as_xyxy() == (40, 30, 55, 45)


def test_segmentation_tolerance_and_validation():
    seg = np.zeros((10, 10, 3), np.uint8)
    seg[2:8, 2:8] = (254, 1, 0)
    assert segmentation_to_boxes(seg, {1: (255, 0, 0)}, min_pixels=1) == []
    assert len(segmentation_to_boxes(seg, {1: (255, 0, 0)}, min_pixels=1, tolerance=2)) == 1
    with pytest.raises(ValueError):
        segmentation_to_boxes(np.zeros((10, 10)), {1: (1, 2, 3)})


# ── thermal ───────────────────────────────────────────────────────────────────
def test_detect_hot_blobs_boxes_centroids_and_noise():
    ir = np.full((60, 80), 30, np.uint8)
    ir[10:20, 10:30] = 220                   # 200 px
    ir[40:50, 60:65] = 240                   # 50 px
    ir[0:2, 78:80] = 255                     # 4 px noise
    blobs = detect_hot_blobs(ir, threshold=200, min_area=20)
    assert len(blobs) == 2
    assert blobs[0].box.as_xyxy() == (10, 10, 30, 20) and blobs[0].area == 200
    assert blobs[0].centroid == pytest.approx((19.5, 14.5))
    assert blobs[1].mean_intensity == pytest.approx(240)


def test_detect_hot_blobs_three_channel_and_otsu():
    ir = np.full((40, 40, 3), 20, np.uint8)
    ir[5:15, 5:15] = 180
    assert len(detect_hot_blobs(ir, threshold="otsu", min_area=10)) == 1
    assert detect_hot_blobs(np.full((10, 10), 50, np.uint8), threshold=200) == []


def test_thermal_scenario_calibration_hotspot_is_false_positive():
    """Measured IR (unreal/maps/scenario_calibration.json): victim ID 200 → ≈219, hot spot ID 255
    → ≈244, default victim ID 100 → ≈154. Only victim IDs are in the colour map, so a hot spot
    can never be ground truth; at the calibrated 205 threshold it is a thermal false positive."""
    seg = np.zeros((80, 100, 3), np.uint8)
    ir = np.zeros((80, 100), np.uint8)
    seg[10:30, 10:20] = (107, 68, 190)          # victim, ID 200
    ir[10:30, 10:20] = 219
    seg[50:60, 70:80] = (1, 2, 3)               # hot spot, ID 255 (not in the victim map)
    ir[50:60, 70:80] = 244
    ir[40:60, 30:40] = 154                      # victim on the default ID 100 path
    gts = segmentation_to_boxes(seg, {200: (107, 68, 190)})
    dets = [b.box for b in detect_hot_blobs(ir, threshold=205, min_area=20)]
    assert len(gts) == 1 and len(dets) == 2     # ID-100 victim is invisible at 205
    m = evaluate([(dets, gts)], conf_threshold=0.5)
    assert (m.tp, m.fp, m.fn) == (1, 1, 0)


# ── metrics ───────────────────────────────────────────────────────────────────
def test_metrics_perfect_and_empty():
    gts = [Box(0, 0, 10, 10), Box(20, 20, 30, 30)]
    m = evaluate([(list(gts), gts)])
    assert (m.precision, m.recall, m.f1, m.map50, m.map50_95) == (1.0, 1.0, 1.0, 1.0, 1.0)
    m = evaluate([([], gts)])
    assert m.recall == 0.0 and m.map50 == 0.0 and m.fn == 2


def test_metrics_fp_fn_and_ap_ranking():
    gts = [Box(0, 0, 10, 10), Box(20, 20, 30, 30)]
    dets = [Box(0, 0, 10, 10, 0.9), Box(50, 50, 60, 60, 0.8), Box(20, 20, 30, 30, 0.3)]
    m = evaluate([(dets, gts)], conf_threshold=0.5)
    assert (m.tp, m.fp, m.fn) == (1, 1, 1)
    assert m.precision == pytest.approx(0.5) and m.recall == pytest.approx(0.5)
    # PR points: (R .5, P 1), (R .5, P .5), (R 1, P 2/3) → envelope 1.0 up to R .5, 2/3 after
    expected = (51 * 1.0 + 50 * (2 / 3)) / 101
    assert average_precision([(dets, gts)], 0.5) == pytest.approx(expected)


def test_map_strict_iou_drops_loose_boxes():
    gts = [Box(0, 0, 10, 10)]
    dets = [Box(0, 0, 10, 12, 0.9)]          # IoU = 100/120 ≈ 0.83
    m = evaluate([(dets, gts)])
    assert m.map50 == 1.0
    assert m.map50_95 == pytest.approx(0.7)  # matched at 0.50 … 0.80 (7 of 10 thresholds)


def test_no_double_matching():
    gts = [Box(0, 0, 10, 10)]
    dets = [Box(0, 0, 10, 10, 0.9), Box(0, 0, 10, 10, 0.8)]
    m = evaluate([(dets, gts)])
    assert (m.tp, m.fp) == (1, 1)


# ── detector ──────────────────────────────────────────────────────────────────
def test_detector_falls_back_without_weights(tmp_path):
    det = YoloDetector(weights=tmp_path / "missing.pt")
    assert det.backend == "simulated"
    resp = SimpleNamespace(image_data_uint8=bytes(64 * 48 * 3), width=64, height=48)
    ok, conf = det.process_frame(resp, distance_to_target=3.0)
    assert ok and conf == pytest.approx(0.99)
    assert det.detect(np.zeros((10, 10, 3), np.uint8)) == []
    with pytest.raises(RuntimeError):
        YoloDetector(backend="yolo", weights=tmp_path / "missing.pt")


def test_person_detector_unavailable_returns_empty(tmp_path):
    pd = PersonDetector(weights=tmp_path / "missing.pt")
    assert not pd.available and "weights not found" in pd.load_error
    assert pd.detect(np.zeros((32, 32, 3), np.uint8)) == []


def _bus_image():
    pytest.importorskip("ultralytics")
    import cv2
    import ultralytics

    p = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
    if not p.exists():
        pytest.skip("ultralytics sample image not bundled")
    return cv2.imread(str(p))[:, :, ::-1].copy()


@pytest.fixture(scope="module")
def real_yolo():
    pd = PersonDetector()
    if not pd.available:
        pytest.skip(f"YOLO weights unavailable: {pd.load_error}")
    return pd


def test_real_yolo_finds_people(real_yolo):
    rgb = _bus_image()
    boxes = real_yolo.detect(rgb)
    assert len(boxes) >= 3, "the ultralytics bus.jpg sample has 4 people"
    assert all(b.label == 0 for b in boxes)
    assert boxes[0].score > 0.7
    assert real_yolo.detect(np.full((240, 320, 3), 128, np.uint8)) == []


def test_yolo_backend_process_frame(real_yolo):
    rgb = _bus_image()
    h, w = rgb.shape[:2]
    resp = SimpleNamespace(image_data_uint8=rgb[:, :, ::-1].tobytes(), width=w, height=h)
    det = YoloDetector(backend="yolo", detector=real_yolo)
    ok, conf = det.process_frame(resp, distance_to_target=1e9)   # distance ignored by YOLO
    assert ok and conf > 0.5 and len(det.last_detections) >= 3
    blank = SimpleNamespace(image_data_uint8=bytes(64 * 48 * 3), width=64, height=48)
    assert det.process_frame(blank, distance_to_target=1.0) == (False, 0.0)


# ── dataset + eval script ─────────────────────────────────────────────────────
def test_fixture_roundtrip(tmp_path):
    make_synthetic_fixture(tmp_path, n_frames=3)
    samples = list(iter_samples(tmp_path))
    assert [s.stem for s in samples] == ["frame000", "frame001", "frame002"]
    assert segmentation_to_boxes(samples[0].seg, samples[0].id_color_map) == []
    assert samples[1].ir is not None and samples[1].ir.ndim == 2
    gts = segmentation_to_boxes(samples[1].seg, samples[1].id_color_map)
    assert len(gts) >= 1
    # Scene colours survive the RGB round trip at a victim pixel.
    g = gts[0]
    assert tuple(samples[1].scene[int(g.y1), int(g.x1)]) == (60, 40, 30)


def test_eval_script_on_fixture(tmp_path):
    import csv

    from scripts import eval_vision

    out = tmp_path / "vision"
    assert eval_vision.main(["--fixture", "--out", str(out), "--detectors", "thermal"]) == 0
    rows = list(csv.DictReader(open(out / "fixture_summary.csv")))
    assert len(rows) == 1 and rows[0]["detector"] == "thermal"
    for k in ("precision", "recall", "f1", "map50", "map50_95"):
        assert float(rows[0][k]) == pytest.approx(1.0)
    per_image = list(csv.DictReader(open(out / "fixture_per_image.csv")))
    assert len(per_image) == 4


def test_background_colour_victim_rejected_and_override(tmp_path):
    import json

    make_synthetic_fixture(tmp_path, n_frames=2)
    (tmp_path / "id_color_map.json").write_text(json.dumps({"1": [0, 0, 0]}))
    with pytest.raises(ValueError, match="background"):
        list(iter_samples(tmp_path))
    samples = list(iter_samples(tmp_path, {"1": [255, 0, 0]}))
    assert samples[0].id_color_map == {1: (255, 0, 0)}


def test_eval_script_rejects_unknown_detector(tmp_path):
    from scripts import eval_vision

    with pytest.raises(SystemExit):
        eval_vision.main(["--fixture", "--out", str(tmp_path), "--detectors", "magic"])

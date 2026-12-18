"""Evaluate victim detection against AirSim segmentation ground truth.

Reads a folder of saved frames (see ``swarmsar/perception/vision/dataset.py``
for the format: ``<stem>_scene.png``, ``<stem>_seg.png``, optional
``<stem>_ir.png`` and ``id_color_map.json``), builds ground-truth boxes from
the segmentation images, runs the selected detectors and writes:

    outputs/vision/<tag>_summary.csv    one row per detector: P, R, F1, mAP@0.5, mAP@0.5:0.95
    outputs/vision/<tag>_per_image.csv  per frame and detector: n_gt, n_det, TP, FP, FN

Detectors:
    yolo     pretrained YOLOv8n "person" boxes on the scene image
    thermal  hot-blob boxes on the infrared image (frames without IR are skipped)

Examples:
    python scripts/eval_vision.py --fixture                       # synthetic data, no simulator
    python scripts/eval_vision.py --data D:/captures/run1 --tag run1 --detectors yolo,thermal
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from swarmsar import paths  # noqa: E402
from swarmsar.perception.vision.boxes import Box  # noqa: E402
from swarmsar.perception.vision.dataset import iter_samples, make_synthetic_fixture  # noqa: E402
from swarmsar.perception.vision.ground_truth import segmentation_to_boxes  # noqa: E402
from swarmsar.perception.vision.metrics import evaluate, match_image  # noqa: E402
from swarmsar.perception.vision.thermal import detect_hot_blobs  # noqa: E402

SUMMARY_FIELDS = ["detector", "n_images", "n_gt", "n_det", "tp", "fp", "fn", "precision", "recall",
                  "f1", "map50", "map50_95", "conf_threshold", "iou_threshold"]


def run(
    data: Path,
    out_dir: Path,
    tag: str,
    detectors: Sequence[str] = ("yolo", "thermal"),
    conf: float = 0.5,
    iou_thr: float = 0.5,
    min_gt_pixels: int = 20,
    ir_threshold=200,
    ir_min_area: int = 20,
    weights: Optional[str] = None,
    id_color_map: Optional[Dict] = None,
) -> List[Dict]:
    """Evaluate and write the CSVs; returns the summary rows."""
    yolo = None
    if "yolo" in detectors:
        from swarmsar.perception.vision.detector import PersonDetector
        yolo = PersonDetector(weights=weights, conf=0.001)   # low conf so AP sees the full PR curve
        if not yolo.available:
            print(f"[eval_vision] skipping yolo: {yolo.load_error}")
            yolo = None

    pairs: Dict[str, list] = {d: [] for d in detectors}
    per_image_rows: List[Dict] = []
    for s in iter_samples(data, id_color_map):
        gts = segmentation_to_boxes(s.seg, s.id_color_map, min_pixels=min_gt_pixels)
        dets_by: Dict[str, List[Box]] = {}
        if yolo is not None:
            dets_by["yolo"] = yolo.detect(s.scene)
        if "thermal" in detectors and s.ir is not None:
            dets_by["thermal"] = [b.box for b in detect_hot_blobs(s.ir, ir_threshold, ir_min_area)]
        for name, dets in dets_by.items():
            pairs[name].append((dets, gts))
            kept = [d for d in dets if d.score >= conf]
            m = match_image(kept, gts, iou_thr)
            tp = sum(1 for _, t in m if t)
            per_image_rows.append({"frame": s.stem, "detector": name, "n_gt": len(gts),
                                   "n_det": len(kept), "tp": tp, "fp": len(kept) - tp,
                                   "fn": len(gts) - tp})

    summary: List[Dict] = []
    for name, p in pairs.items():
        if not p:
            continue
        row = {"detector": name, **evaluate(p, conf_threshold=conf, iou_threshold=iou_thr).as_dict()}
        summary.append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{tag}_summary.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        wr.writeheader()
        for row in summary:
            wr.writerow({k: (f"{v:.4f}" if isinstance(v, float) and not math.isnan(v) else v)
                         for k, v in row.items()})
    with open(out_dir / f"{tag}_per_image.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["frame", "detector", "n_gt", "n_det", "tp", "fp", "fn"])
        wr.writeheader()
        wr.writerows(per_image_rows)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", type=Path, help="folder of saved frames")
    src.add_argument("--fixture", action="store_true", help="generate and evaluate the synthetic fixture")
    ap.add_argument("--tag", default=None, help="output file prefix (default: folder name / 'fixture')")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: outputs/vision)")
    ap.add_argument("--detectors", default="yolo,thermal", help="comma list of: yolo, thermal")
    ap.add_argument("--conf", type=float, default=0.5, help="confidence threshold for P/R/F1")
    ap.add_argument("--iou", type=float, default=0.5, help="IoU threshold for P/R/F1")
    ap.add_argument("--min-gt-pixels", type=int, default=20)
    ap.add_argument("--ir-threshold", default="200", help="int, or 'otsu'")
    ap.add_argument("--ir-min-area", type=int, default=20)
    ap.add_argument("--weights", default=None, help="YOLO weights (default weights/yolov8n.pt)")
    ap.add_argument("--id-color-map", default=None,
                    help='victim ID→RGB override, JSON text or a .json path, e.g. \'{"200": [107, 68, 190]}\'')
    args = ap.parse_args(argv)
    cmap = None
    if args.id_color_map:
        import json
        text = args.id_color_map
        cmap = json.loads(Path(text).read_text() if text.strip().endswith(".json") else text)

    out = args.out or paths.output_dir("vision")
    if args.fixture:
        data = make_synthetic_fixture(out / "fixture")
        tag = args.tag or "fixture"
    else:
        data, tag = args.data, args.tag or args.data.name
    ir_thr = args.ir_threshold if args.ir_threshold == "otsu" else int(args.ir_threshold)
    dets = [d.strip() for d in args.detectors.split(",") if d.strip()]
    bad = set(dets) - {"yolo", "thermal"}
    if bad:
        ap.error(f"unknown detector(s): {', '.join(sorted(bad))}")

    summary = run(data, out, tag, dets, args.conf, args.iou, args.min_gt_pixels, ir_thr,
                  args.ir_min_area, args.weights, cmap)
    if not summary:
        print("[eval_vision] no detector produced results (no frames, or no IR / YOLO)")
    for row in summary:
        print(f"{row['detector']:8s} imgs={row['n_images']} gt={row['n_gt']} P={row['precision']:.3f} "
              f"R={row['recall']:.3f} F1={row['f1']:.3f} mAP50={row['map50']:.3f} "
              f"mAP50-95={row['map50_95']:.3f}")
    print(f"[eval_vision] wrote {out / (tag + '_summary.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

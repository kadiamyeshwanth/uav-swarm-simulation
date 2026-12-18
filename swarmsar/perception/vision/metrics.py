"""Detection metrics: precision / recall / F1 at a confidence threshold, and
COCO-style AP (101-point interpolated) at one or several IoU thresholds.

Single class ("person"/victim), so mAP is AP averaged over IoU thresholds:
``mAP@0.5`` is AP at IoU 0.5 and ``mAP@0.5:0.95`` averages IoU 0.50, 0.55 … 0.95.

Matching follows COCO: detections are taken in descending score order and each
is matched to the unmatched ground-truth box it overlaps most, if that IoU is
at least the threshold; otherwise it is a false positive.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from swarmsar.perception.vision.boxes import Box, iou

COCO_IOUS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))


def match_image(dets: Sequence[Box], gts: Sequence[Box], iou_thr: float) -> List[Tuple[float, bool]]:
    """``[(score, is_true_positive), ...]`` for one image's detections."""
    order = sorted(range(len(dets)), key=lambda i: dets[i].score, reverse=True)
    taken = [False] * len(gts)
    out: List[Tuple[float, bool]] = []
    for i in order:
        best_j, best_iou = -1, iou_thr
        for j, g in enumerate(gts):
            if taken[j]:
                continue
            o = iou(dets[i], g)
            if o >= best_iou:
                best_j, best_iou = j, o
        if best_j >= 0:
            taken[best_j] = True
        out.append((dets[i].score, best_j >= 0))
    return out


def average_precision(
    per_image: Sequence[Tuple[Sequence[Box], Sequence[Box]]], iou_thr: float
) -> float:
    """COCO 101-point interpolated AP over a dataset of ``(dets, gts)`` pairs.

    Returns ``nan`` when there is no ground truth at all.
    """
    n_gt = sum(len(g) for _, g in per_image)
    if n_gt == 0:
        return float("nan")
    scored: List[Tuple[float, bool]] = []
    for dets, gts in per_image:
        scored.extend(match_image(dets, gts, iou_thr))
    if not scored:
        return 0.0
    scored.sort(key=lambda t: t[0], reverse=True)
    tp = np.cumsum([1 if t else 0 for _, t in scored])
    fp = np.cumsum([0 if t else 1 for _, t in scored])
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1)
    # Precision envelope (monotone non-increasing from the right).
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    ap = 0.0
    for r in np.linspace(0.0, 1.0, 101):
        idx = np.searchsorted(recall, r, side="left")
        ap += precision[idx] if idx < len(precision) else 0.0
    return float(ap / 101.0)


@dataclass
class DetectionMetrics:
    n_images: int
    n_gt: int
    n_det: int          # detections at or above the confidence threshold
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    map50: float
    map50_95: float
    conf_threshold: float
    iou_threshold: float

    def as_dict(self) -> Dict[str, float]:
        return dict(self.__dict__)


def evaluate(
    per_image: Sequence[Tuple[Sequence[Box], Sequence[Box]]],
    conf_threshold: float = 0.5,
    iou_threshold: float = 0.5,
) -> DetectionMetrics:
    """All metrics for a dataset. AP uses every detection passed in (feed low-confidence
    detections, e.g. conf ≥ 0.001, for a meaningful AP); P/R/F1 use only those with
    ``score >= conf_threshold``."""
    tp = fp = n_det = 0
    n_gt = sum(len(g) for _, g in per_image)
    for dets, gts in per_image:
        kept = [d for d in dets if d.score >= conf_threshold]
        n_det += len(kept)
        m = match_image(kept, gts, iou_threshold)
        tp += sum(1 for _, t in m if t)
        fp += sum(1 for _, t in m if not t)
    fn = n_gt - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / n_gt if n_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    aps = [average_precision(per_image, t) for t in COCO_IOUS]
    return DetectionMetrics(
        n_images=len(per_image), n_gt=n_gt, n_det=n_det, tp=tp, fp=fp, fn=fn,
        precision=precision, recall=recall, f1=f1,
        map50=aps[0], map50_95=float(np.mean(aps)) if n_gt else float("nan"),
        conf_threshold=conf_threshold, iou_threshold=iou_threshold,
    )

"""Read scenario audio trials for calibration without changing the evaluator.

The input is the combined scenario_trials.csv written by scripts/eval_audio.py.
This module only validates and aggregates evidence. It does not fit a curve,
change a simulation, or establish physical sensor performance.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


_REQUIRED = {"scenario", "distance_m", "trial", "detected", "err_deg"}


@dataclass(frozen=True)
class AudioDistanceBin:
    distance_m: float
    trials: int
    detected_trials: int
    doa_rmse_deg: float | None


def read_scenario_trials(path: str | Path, scenario: str) -> list[AudioDistanceBin]:
    """Count all blocks at each distance and measure error only on reports.

    "Detected" means the evaluator reported a bearing on a source-present
    trial. This may include a false report. Blocks without a bearing contribute
    a failure to the detection count and have no angular error.
    """
    counts: dict[float, int] = {}
    errors: dict[float, list[float]] = {}
    seen: set[tuple[float, int]] = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        missing = _REQUIRED.difference(fields)
        if missing:
            raise ValueError(f"{path}: missing scenario trial columns: {', '.join(sorted(missing))}")
        if len(fields) != len(set(fields)):
            raise ValueError(f"{path}: duplicate CSV header")
        for row in reader:
            if row["scenario"] != scenario:
                continue
            context = f"{path}:{reader.line_num}"
            try:
                distance_m = float(row["distance_m"])
                trial = int(row["trial"])
                detected = row["detected"]
                error_text = row["err_deg"]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{context}: invalid distance or trial ID") from exc
            if not math.isfinite(distance_m) or distance_m < 0 or trial < 0:
                raise ValueError(f"{context}: distance and trial ID must be finite and nonnegative")
            key = distance_m, trial
            if key in seen:
                raise ValueError(f"{context}: duplicate trial for {scenario!r} at distance {distance_m} m")
            seen.add(key)
            if detected not in ("0", "1") or error_text is None:
                raise ValueError(f"{context}: expected a detected flag and an error field")
            counts[distance_m] = counts.get(distance_m, 0) + 1
            if detected == "0":
                if error_text.strip().lower() not in ("", "nan"):
                    raise ValueError(f"{context}: nondetection must have no angular error")
                continue
            try:
                error_deg = float(error_text)
            except ValueError as exc:
                raise ValueError(f"{context}: detected trial needs an angular error in degrees") from exc
            if not math.isfinite(error_deg) or not 0 <= error_deg <= 180:
                raise ValueError(f"{context}: expected a finite absolute wrapped error in [0, 180] degrees")
            errors.setdefault(distance_m, []).append(error_deg)

    if not counts:
        raise ValueError(f"{path}: no audio trials for scenario {scenario!r}")

    result = []
    for distance_m, n_trials in sorted(counts.items()):
        values = errors.get(distance_m, [])
        rmse_deg = math.sqrt(math.fsum(error**2 for error in values) / len(values)) if values else None
        result.append(AudioDistanceBin(distance_m, n_trials, len(values), rmse_deg))
    return result


def doa_scale_table(bins: Sequence[AudioDistanceBin]) -> dict:
    """Build the scenario loader's angular scale table in degrees.

    RMSE can approximate sigma for a zero-centered Gaussian error model.
    It is conditional on a report, includes any bias, and is not an independent
    estimate of noise variance. Empty bins remain in the detection fit and
    appear here as missing scale observations. The caller must review scale
    coverage because the current runtime interpolator holds endpoint values
    outside the supported distance interval.
    """
    ordered = sorted(bins, key=lambda row: row.distance_m)
    if len({row.distance_m for row in ordered}) != len(ordered):
        raise ValueError("distance bins must be unique")
    observed = [row for row in ordered if row.doa_rmse_deg is not None]
    if len(observed) < 2:
        raise ValueError("angular interpolation needs detections at two or more distances")
    return {
        "distance_m": [row.distance_m for row in observed],
        "sigma_deg": [row.doa_rmse_deg for row in observed],
        "detected_trials": [row.detected_trials for row in observed],
        "missing_scale_distance_m": [row.distance_m for row in ordered if row.doa_rmse_deg is None],
        "statistic": "conditional_rmse_deg_about_zero",
    }

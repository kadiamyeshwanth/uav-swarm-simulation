"""Central filesystem locations used by SwarmSAR.

All run outputs (telemetry, rescue packages, logs, checkpoints, experiment
results) go under one output root so they never mix with source code.

The root is taken from the ``SWARMSAR_OUTPUT_DIR`` environment variable, or
falls back to ``<repo>/outputs``. On a machine where the repo drive is small,
point the variable at a larger drive, e.g. ``D:/swarmsar_outputs``.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = REPO_ROOT / "weights"


def output_root() -> Path:
    """Return the output root, creating it if needed."""
    root = Path(os.environ.get("SWARMSAR_OUTPUT_DIR", REPO_ROOT / "outputs"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def output_dir(*parts: str) -> Path:
    """Return a sub-directory of the output root, creating it if needed."""
    path = output_root().joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def telemetry_path() -> Path:
    """Live telemetry snapshot written by the env and read by the dashboard."""
    return output_dir("live") / "telemetry.json"


def rescue_packages_dir() -> Path:
    return output_dir("rescue_packages")


def base_station_log_path() -> Path:
    return output_dir("rescue_packages") / "base_station_log.jsonl"


def checkpoints_dir() -> Path:
    return output_dir("checkpoints")


def training_dir() -> Path:
    return output_dir("training")

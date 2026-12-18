"""
scenarios.py — disaster-scenario specs and measured sensor models for FastEnv
=============================================================================

Two files, both under ``configs/``:

* ``scenarios.yaml`` — the single source of truth for what a scenario *is*
  (visibility, noise, victim occlusion range, hot-spot count, …). Owned by the
  scenario design (configs/SCENARIOS.md); FastEnv reads it, never copies it.
* ``scenario_sensor_models.yaml`` — sensor curves *fitted from measurements*
  by ``scripts/fit_scenario_models.py`` (Unreal frame captures scored with
  ``scripts/eval_vision.py``; audio from ``scripts/eval_audio.py``). Each entry
  records the files it was fitted from. FastEnv refuses to run a scenario that
  has no entry here (:class:`ScenarioNotCalibrated`) instead of inventing numbers.

Curve model (per sensor, per scenario): the per-frame probability of a correct
detection of a target at horizontal distance ``d`` with occluded fraction ``o``::

    p(d, o) = p_max / (1 + exp((d − d50) / scale)) · (1 − o) ** occlusion_k

``occlusion_k`` is fitted when the captures label occlusion, otherwise it is 0
and the curve is the scenario average over the captured occlusions (recorded
as ``occlusion_effect: scenario_average``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

from swarmsar import paths

SCENARIOS_FILE = paths.REPO_ROOT / "configs" / "scenarios.yaml"
SENSOR_MODELS_FILE = paths.REPO_ROOT / "configs" / "scenario_sensor_models.yaml"
SCENARIO_NAMES = ("clear", "forest", "smoke", "night", "fire")


class ScenarioNotCalibrated(RuntimeError):
    """A scenario was requested whose sensor curves have not been measured yet."""


@dataclass
class Curve:
    p_max: float
    d50: float
    scale: float
    occlusion_k: float = 0.0
    d_measured: List[float] = field(default_factory=lambda: [0.0, 0.0])   # range covered by data

    def p(self, d: float, occlusion: float = 0.0) -> float:
        z = (d - self.d50) / max(self.scale, 1e-6)
        base = self.p_max / (1.0 + math.exp(min(z, 700.0)))
        return base * (1.0 - occlusion) ** self.occlusion_k

    def max_range(self, eps: float = 1e-3) -> float:
        """Distance beyond which p < eps (targets further away are not even sampled)."""
        if self.p_max <= eps:
            return 0.0
        return self.d50 + self.scale * math.log(self.p_max / eps - 1.0)

    @classmethod
    def from_dict(cls, d: dict) -> "Curve":
        return cls(p_max=float(d["p_max"]), d50=float(d["d50"]), scale=float(d["scale"]),
                   occlusion_k=float(d.get("occlusion_k", 0.0)),
                   d_measured=[float(x) for x in d.get("d_measured", [0.0, 0.0])])


@dataclass
class ScenarioModel:
    name: str
    spec: dict                      # the scenarios.yaml entry
    camera: Curve                   # RGB (YOLO) confirmation
    thermal: Curve                  # thermal confirmation / detection of a victim
    thermal_false_alarm: Optional[Curve]   # thermal detection of a hot spot (None if no hot spots)
    audio: Curve                    # VAD detection of a calling victim
    doa_sigma_deg: Dict[str, List[float]]  # {"distance_m": [...], "sigma_deg": [...]} (interpolated)
    sources: dict

    @property
    def occlusion_range(self):
        lo, hi = self.spec.get("victim_occlusion", [0.0, 0.0])
        return float(lo), float(hi)

    @property
    def hot_spots(self) -> int:
        return int(self.spec.get("hot_spots", 0))

    def doa_sigma_rad(self, d: float) -> float:
        xs, ys = self.doa_sigma_deg["distance_m"], self.doa_sigma_deg["sigma_deg"]
        return math.radians(float(np.interp(d, xs, ys)))


def load_specs(path: Optional[Path] = None) -> dict:
    data = yaml.safe_load(Path(path or SCENARIOS_FILE).read_text(encoding="utf-8"))
    return data["scenarios"]


def load_model(name: str, scenarios_file: Optional[str] = None,
               sensor_models_file: Optional[str] = None) -> ScenarioModel:
    specs = load_specs(Path(scenarios_file) if scenarios_file else None)
    if name not in specs:
        raise ValueError(f"unknown scenario {name!r}; defined in scenarios.yaml: {sorted(specs)}")
    mpath = Path(sensor_models_file) if sensor_models_file else SENSOR_MODELS_FILE
    fitted = {}
    if mpath.exists():
        fitted = (yaml.safe_load(mpath.read_text(encoding="utf-8")) or {}).get("scenarios", {}) or {}
    if name not in fitted:
        raise ScenarioNotCalibrated(
            f"scenario {name!r} has no measured sensor model in {mpath}. FastEnv only runs measured "
            f"scenarios: capture Unreal frames (outputs/vision/scenarios/{name}/), score them with "
            f"scripts/eval_vision.py, run the audio evaluation (outputs/audio/scenarios/{name}/), then "
            f"`python scripts/fit_scenario_models.py --scenarios {name}`. "
            f"Use scenario 'clear' (default) for the WP-0 sensor models.")
    f = fitted[name]
    spec = specs[name]
    if int(spec.get("hot_spots", 0)) > 0 and not f.get("thermal_false_alarm"):
        raise ScenarioNotCalibrated(
            f"scenario {name!r} has hot spots but no measured thermal false-alarm curve "
            f"(captures need a hotspot_distance_m column).")
    return ScenarioModel(
        name=name, spec=spec,
        camera=Curve.from_dict(f["camera"]), thermal=Curve.from_dict(f["thermal"]),
        thermal_false_alarm=Curve.from_dict(f["thermal_false_alarm"]) if f.get("thermal_false_alarm") else None,
        audio=Curve.from_dict(f["audio"]), doa_sigma_deg=f["doa_sigma_deg"], sources=f.get("sources", {}))

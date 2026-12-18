"""Fit FastEnv scenario sensor curves from measurements → configs/scenario_sensor_models.yaml.

    python scripts/fit_scenario_models.py --scenarios forest smoke night fire

Inputs per scenario <name> (missing data → error, never a placeholder):
  outputs/vision/scenarios/<name>/frames.csv     capture metadata: frame, distance_m (horizontal
                                                 distance to the single victim in view; empty if none),
                                                 optional occlusion, optional hotspot_distance_m
  outputs/vision/scenarios/<name>_per_image.csv  scripts/eval_vision.py per-image output
                                                 (--data outputs/vision/scenarios/<name> --tag scenarios/<name>)
  outputs/audio/scenarios/<name>/detection_vs_distance.csv
                                                 distance_m, trials, detection_rate, and rmse_deg or median_err_deg
Curve: p(d, o) = p_max / (1 + exp((d - d50)/scale)) * (1 - o)^k, binomial maximum likelihood.
Each entry records the source files (sha256, rows) and the per-bin observed vs fitted rates.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from swarmsar import paths  # noqa: E402
from swarmsar.env.scenarios import SENSOR_MODELS_FILE  # noqa: E402

MIN_TRIALS, MIN_BINS = 50, 3


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fit_curve(d, succ, trials, occ=None) -> dict:
    d, succ, trials = map(lambda a: np.asarray(a, float), (d, succ, trials))
    if trials.sum() < MIN_TRIALS or len(np.unique(np.round(d))) < MIN_BINS:
        raise ValueError(f"not enough data to fit ({trials.sum():.0f} trials, {len(np.unique(np.round(d)))} distances)")
    use_k = occ is not None and np.ptp(occ) > 0.05
    o = np.zeros_like(d) if occ is None else np.asarray(occ, float)

    def nll(x):
        pm, d50, sc = 1 / (1 + math.exp(-x[0])), x[1], math.exp(x[2])
        k = math.exp(x[3]) if use_k else 0.0
        p = pm / (1 + np.exp(np.clip((d - d50) / sc, -50, 50))) * (1 - o) ** k
        p = np.clip(p, 1e-9, 1 - 1e-9)
        return -(succ * np.log(p) + (trials - succ) * np.log(1 - p)).sum()

    x0 = [2.0, float(np.median(d)), math.log(max(np.std(d), 1.0)), 0.0]
    r = minimize(nll, x0[: 4 if use_k else 3], method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-4})
    x = r.x
    out = {"p_max": float(1 / (1 + math.exp(-x[0]))), "d50": float(x[1]), "scale": float(math.exp(x[2])),
           "occlusion_k": float(math.exp(x[3])) if use_k else 0.0,
           "occlusion_effect": "fitted" if use_k else "scenario_average",
           "d_measured": [float(d.min()), float(d.max())], "n_trials": int(trials.sum())}
    bins = pd.DataFrame({"d": np.round(d), "s": succ, "t": trials}).groupby("d").sum()
    out["bins"] = [{"distance_m": float(k), "trials": int(v.t), "observed": float(v.s / v.t)} for k, v in bins.iterrows()]
    return out


def vision_curves(name: str) -> tuple:
    root = paths.REPO_ROOT / "outputs" / "vision" / "scenarios"
    meta_p, per_p = root / name / "frames.csv", root / f"{name}_per_image.csv"
    for p in (meta_p, per_p):
        if not p.exists():
            raise FileNotFoundError(f"{name}: missing {p}")
    meta, per = pd.read_csv(meta_p), pd.read_csv(per_p)
    per["frame"] = per["frame"].astype(str).map(lambda s: Path(s).stem.replace("_scene", ""))
    meta["frame"] = meta["frame"].astype(str).map(lambda s: Path(s).stem.replace("_scene", ""))
    df = per.merge(meta, on="frame", how="inner")
    res = {}
    for det, key in (("yolo", "camera"), ("thermal", "thermal")):
        g = df[(df["detector"] == det) & df["distance_m"].notna() & (df["n_gt"] > 0)]
        res[key] = fit_curve(g["distance_m"], g["tp"], g["n_gt"], g["occlusion"] if "occlusion" in g else None)
    if "hotspot_distance_m" in df:
        g = df[(df["detector"] == "thermal") & df["hotspot_distance_m"].notna()]
        if len(g):
            res["thermal_false_alarm"] = fit_curve(g["hotspot_distance_m"], (g["fp"] > 0).astype(float),
                                                   np.ones(len(g)))
    src = [{"file": str(p.relative_to(paths.REPO_ROOT)), "sha256": sha(p), "rows": n}
           for p, n in ((meta_p, len(meta)), (per_p, len(per)))]
    return res, src


def audio_curves(name: str) -> tuple:
    p = paths.REPO_ROOT / "outputs" / "audio" / "scenarios" / name / "detection_vs_distance.csv"
    if not p.exists():
        raise FileNotFoundError(f"{name}: missing {p}")
    a = pd.read_csv(p).sort_values("distance_m")
    curve = fit_curve(a["distance_m"], a["detection_rate"] * a["trials"], a["trials"])
    col = "rmse_deg" if "rmse_deg" in a else "median_err_deg"
    sig = {"distance_m": a["distance_m"].astype(float).tolist(), "sigma_deg": a[col].astype(float).tolist(),
           "column": col}
    return curve, sig, [{"file": str(p.relative_to(paths.REPO_ROOT)), "sha256": sha(p), "rows": len(a)}]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenarios", nargs="+", required=True)
    ap.add_argument("--out", default=str(SENSOR_MODELS_FILE))
    args = ap.parse_args()
    out = Path(args.out)
    data = (yaml.safe_load(out.read_text(encoding="utf-8")) if out.exists() else None) or {}
    data.setdefault("scenarios", {})
    for name in args.scenarios:
        vis, vsrc = vision_curves(name)
        aud, sig, asrc = audio_curves(name)
        data["scenarios"][name] = {**vis, "audio": aud, "doa_sigma_deg": sig,
                                   "sources": {"vision": vsrc, "audio": asrc,
                                               "fitted_at": datetime.now(timezone.utc).isoformat()}}
        print(f"[fit] {name}: camera d50 {vis['camera']['d50']:.1f} m, thermal d50 {vis['thermal']['d50']:.1f} m, "
              f"audio d50 {aud['d50']:.1f} m")
    out.write_text("# Written by scripts/fit_scenario_models.py from measurements. Do not edit by hand.\n"
                   + yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    print(f"[fit] wrote {out}")


if __name__ == "__main__":
    main()

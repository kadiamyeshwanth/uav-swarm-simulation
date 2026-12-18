"""Fog density -> visibility by the definition in configs/scenarios.yaml (5 % contrast), no model.

For each density f and distance d: C(f,d) = (sky - target) / sky for the dark pine;
ratio R(f,d) = C(f,d) / C(0,d). Visibility d is reached at the density where R(f,d) = 0.05,
interpolated in log R between measured densities. Rule fixed before measuring (2026-11-22).
Start the build with scripts/launch_capture.ps1. The map's own haze at density 0 is the reference.
Result is merged into unreal/maps/scenario_calibration.json as ``fog_contrast``.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibrate_scenarios as cs  # noqa: E402
from swarmsar.sim.airsim_client import airsim, connect  # noqa: E402
from swarmsar.sim.scene import CALIBRATION_PATH, PARK_DISTANCE_M, GroundGrid, SceneController  # noqa: E402

DENS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
DIST = [20.0, 30.0, 45.0, 60.0]
TARGETS = {"smoke": 30.0, "fire": 60.0}


def main():
    c = connect(); grid = GroundGrid.load(); scene = SceneController(c, grid)
    if json.loads(c.getSettingsString()).get("SimMode") != "ComputerVision":
        raise SystemExit("ComputerVision mode required")
    scene.set_time_of_day(12.0); scene.set_fog(0.0); scene.enable_occlusion()
    for i, v in enumerate(scene.victim_actors):
        cs.put(c, grid, v, PARK_DISTANCE_M, PARK_DISTANCE_M + 10 * i)
    tree = scene._pool("ScenarioTree")[0]
    rows = []
    for d in DIST:
        cs.put(c, grid, tree, cs.SPOT[0] + d, cs.SPOT[1])
        cs.teleport(c, cs.SPOT[0], cs.SPOT[1], (grid.z_at(*cs.SPOT) or 0.0) - 1.2, pitch_cam=0.0)
        scene.set_fog(0.0); time.sleep(1.0)
        m = cs.diff_mask(c, "0", tree, 1, max_frac=0.7)
        for f in DENS:
            scene.set_fog(f); time.sleep(1.2)
            img, = cs.grab(c, "0", [airsim.ImageType.Scene])
            g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(float)
            sky = float(np.median(g[: g.shape[0] // 8])); t = float(g[m].mean())
            rows.append({"distance_m": d, "density": f, "target": t, "sky": sky, "contrast": (sky - t) / max(sky, 1.0)})
        c0 = next(r["contrast"] for r in rows if r["distance_m"] == d and r["density"] == 0.0)
        print(f"d={d:3.0f} ({int(m.sum())} px) R: " + " ".join(
            f"{r['density']}:{r['contrast'] / c0:.3f}" for r in rows if r["distance_m"] == d))
    scene.set_fog(0.0)
    out = {"rule": "R(f,d)=0.05, log-linear between measured densities", "rows": rows, "density": {}}
    for name, d in TARGETS.items():
        rr = [r for r in rows if r["distance_m"] == d]; c0 = rr[0]["contrast"]
        f = np.array([r["density"] for r in rr]); R = np.array([max(r["contrast"] / c0, 1e-4) for r in rr])
        mono = bool(np.all(np.diff(R) <= 0.02)); below = np.where(R <= 0.05)[0]
        if len(below) and below[0] > 0:
            j = int(below[0]); w = (math.log(R[j - 1]) - math.log(0.05)) / (math.log(R[j - 1]) - math.log(R[j]))
            out["density"][name] = float(f[j - 1] + w * (f[j] - f[j - 1]))
        else:
            out["density"][name] = None
        print(f"{name}: visibility {d:.0f} m -> density {out['density'][name]}  (monotonic={mono}, min R={R.min():.3f})")
    cal = json.loads(CALIBRATION_PATH.read_text()); cal["fog_contrast"] = out
    CALIBRATION_PATH.write_text(json.dumps(cal, indent=2))


if __name__ == "__main__":
    main()

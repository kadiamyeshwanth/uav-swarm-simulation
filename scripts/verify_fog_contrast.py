"""One-shot check of the pre-registered smoke / fire fog densities (configs/SCENARIOS.md, fdf6789).

Written 2026-11-22 before any fog frame; revised the same day, still before any fog frame, after review.
Definition: pine-to-sky contrast at 20 m relative to no fog, R = C(density) / C(0),
C = (sky - target) / sky. Targets 0.136 (smoke, density 0.218) and 0.368 (fire, 0.129); a scenario
passes if |R - target| <= 0.05. That allows smoke 0.086-0.186 and fire 0.318-0.418, i.e. a
uniform-haze equivalent of about 24-36 m and 52-69 m. One tree at one spot is a weak test.
No refit, no second attempt, no new metric or density: a failing scenario is reported and dropped.

Steps (start the build with scripts/launch_capture.ps1; check free RAM first):
  1. python scripts/verify_fog_contrast.py view      density 0 only: saves the clear frame, the mask and
     the sky strip. Someone looks: is the strip sky, is the mask the whole tree? If not, change SPOT now.
  2. python scripts/verify_fog_contrast.py approve "what was seen"     records that the view was approved.
  3. python scripts/verify_fog_contrast.py run       once; refuses without an approval or if a result exists.

Fixed: another tree (ScenarioTree_01, the taller pine mesh) and SPOT. A run is BROKEN, not failed, if
  - two consecutive grabs at a density disagree (target or sky level by > 1 grey level), or a frame is
    not different from the previous density (stale), or
  - the tree mask is < 1000 px or > 70 % of the frame, or covers > 30 % of the sky strip, or
  - the no-fog contrast before and after differs by > 5 %, or is < 0.2.
A BROKEN run stores pass = null and prints no verdict; say why before anyone repeats it.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[0] / "unreal" / "maps" / "fog_verification.json"
IMG = HERE.parents[0] / "unreal" / "screenshots" / "fog_verification"
APPROVAL = IMG / "view_approved.json"
SPOT, DIST, TREE = (-30.0, 25.0), 20.0, "ScenarioTree_01"
TARGETS = {"smoke": (0.218, 0.136), "fire": (0.129, 0.368)}
TOL, MAX_STRIP_MASK, AGREE = 0.05, 0.30, 1.0


def levels(gray, mask):
    """(sky, target) grey levels; sky = median of the top eighth WITHOUT the tree mask."""
    h = gray.shape[0] // 8
    keep = ~mask[:h]
    sky = float(np.median(gray[:h][keep])) if keep.any() else float("nan")
    return sky, float(gray[mask].mean())


def mask_problems(mask):
    out = []
    if not 1000 <= mask.sum() <= 0.7 * mask.size:
        out.append(f"tree mask {int(mask.sum())} px of {mask.size}")
    strip = float(mask[: mask.shape[0] // 8].mean())
    if strip > MAX_STRIP_MASK:
        out.append(f"tree covers {strip:.0%} of the sky strip")
    return out


def judge(rows, broken):
    """rows: dicts label/density/sky/target in order clear-before, smoke, fire, clear-after."""
    broken = list(broken)
    c = [(r["sky"] - r["target"]) / max(r["sky"], 1.0) for r in rows]
    c0, c1 = c[0], c[-1]
    if abs(c1 - c0) > 0.05 * abs(c0):
        broken.append(f"no-fog contrast drifted {c0:.3f} -> {c1:.3f}")
    if not c0 >= 0.2:
        broken.append(f"no-fog contrast {c0:.3f} < 0.2")
    for a, b in zip(rows, rows[1:], strict=False):
        if abs(a["sky"] - b["sky"]) <= AGREE and abs(a["target"] - b["target"]) <= AGREE:
            broken.append(f"{b['label']} is not different from {a['label']} (stale frame?)")
    res = {}
    for r, ci in zip(rows[1:-1], c[1:-1], strict=False):
        target = TARGETS[r["label"]][1]
        measured = ci / c0 if c0 else float("nan")
        res[r["label"]] = {"density": r["density"], "target_R": target, "measured_R": measured,
                           "allowed_R": [round(target - TOL, 3), round(target + TOL, 3)],
                           "pass": None if broken else bool(abs(measured - target) <= TOL)}
    return res, broken


def setup():
    sys.path.insert(0, str(HERE))
    import calibrate_scenarios as cs
    from capture_scenario_frames import wait_for_ram
    from swarmsar.sim.airsim_client import airsim, connect
    from swarmsar.sim.scene import PARK_DISTANCE_M, GroundGrid, SceneController
    wait_for_ram()
    c = connect()
    if json.loads(c.getSettingsString()).get("SimMode") != "ComputerVision":
        raise SystemExit("ComputerVision mode required")
    grid = GroundGrid.load()
    scene = SceneController(c, grid)
    scene.set_time_of_day(12.0)
    scene.set_fog(0.0)
    scene.enable_occlusion()
    for i, n in enumerate(scene.victim_actors + scene._pool("ScenarioTree")):
        cs.put(c, grid, n, PARK_DISTANCE_M, PARK_DISTANCE_M + 10 * i)
    cs.put(c, grid, TREE, SPOT[0] + DIST, SPOT[1])
    cs.teleport(c, SPOT[0], SPOT[1], (grid.z_at(*SPOT) or 0.0) - 1.2, pitch_cam=0.0)
    time.sleep(1.0)
    mask = cs.diff_mask(c, "0", TREE, 1, max_frac=1.0)
    cs.tag(c, TREE, 0)
    return scene, mask, lambda: cs.grab(c, "0", [airsim.ImageType.Scene])[0]


def save(name, rgb):
    IMG.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(IMG / name), np.ascontiguousarray(rgb[:, :, ::-1] if rgb.ndim == 3 else rgb))


def view():
    if OUT.exists():
        raise SystemExit("a result already exists")
    _, mask, grab = setup()
    grab()
    img = grab()
    over = img.copy()
    over[mask] = (0.5 * over[mask] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    over[img.shape[0] // 8] = (255, 255, 0)
    save("view_clear.png", img)
    save("view_mask_overlay.png", over)
    sky, target = levels(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(float), mask)
    print(f"view: mask {int(mask.sum())} px, strip covered {mask[: mask.shape[0] // 8].mean():.0%}, sky {sky:.0f}, "
          f"target {target:.0f}; problems: {mask_problems(mask) or 'none'}; images in {IMG}")


def run():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: the check runs once (see configs/SCENARIOS.md)")
    if not APPROVAL.exists() or json.loads(APPROVAL.read_text()).get("spot") != list(SPOT):
        raise SystemExit("no approved view check for this SPOT: run 'view', look at the images, then 'approve'")
    scene, mask, grab = setup()
    broken, rows = mask_problems(mask), []
    save("mask.png", (mask * 255).astype(np.uint8))
    plan = [("clear before", 0.0)] + [(n, d) for n, (d, _) in TARGETS.items()] + [("clear after", 0.0)]
    for label, density in plan:
        scene.set_fog(density)
        time.sleep(1.5)
        grab()                                  # discard: may still show the previous density
        a = grab()
        time.sleep(0.3)
        b = grab()
        la, lb = (levels(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(float), mask) for x in (a, b))
        if max(abs(la[0] - lb[0]), abs(la[1] - lb[1])) > AGREE:
            broken.append(f"{label}: two grabs disagree {la} vs {lb}")
        rows.append({"label": label, "density": density, "sky": lb[0], "target": lb[1], "first_grab": la})
        save(f"{label.replace(' ', '_')}.png", b)
    scene.set_fog(0.0)
    res, broken = judge(rows, broken)
    OUT.write_text(json.dumps({"measured": time.strftime("%Y-%m-%d %H:%M"), "tree": TREE, "spot": SPOT,
                               "mask_px": int(mask.sum()), "broken": broken, "result": res, "raw": rows}, indent=2))
    for r in rows:
        print("raw", r)
    if broken:
        print("BROKEN, no verdict: " + "; ".join(broken))
    else:
        for n, r in res.items():
            print(f"{n}: measured R {r['measured_R']:.3f}, allowed {r['allowed_R']} -> {'PASS' if r['pass'] else 'FAIL'}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "view":
        view()
    elif mode == "approve" and len(sys.argv) > 2:
        IMG.mkdir(parents=True, exist_ok=True)
        APPROVAL.write_text(json.dumps({"spot": list(SPOT), "seen": sys.argv[2], "at": time.strftime("%Y-%m-%d %H:%M")}))
    elif mode == "run":
        run()
    else:
        raise SystemExit(__doc__)

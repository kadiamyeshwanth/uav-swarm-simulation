"""Measure the scenario mappings in the running SwarmSAR build -> unreal/maps/scenario_calibration.json.

Start the packaged build first (``powershell -File scripts\\launch_demo.ps1 -Drones 1``), then:

    python scripts/calibrate_scenarios.py

Measures (nothing is assumed):
  ir              mean infrared value of a victim tagged with each segmentation ID (downward
                  camera) -> "hot spot" ID = hottest ID that is not a victim ID.
  tree_height_m   height of the canopy pine (downward distance sensor over the trunk).
  tree_occlusion  fraction of a victim's segmentation pixels hidden, seen straight down from
                  the forest capture altitude (tree top + clearance), with the pine trunk at
                  horizontal offset r, averaged over 4 directions and both poses.
  fog             contrast of a standing victim against its immediate surroundings in the
                  forward camera at 5-40 m for each AirSim fog density; fits
                  C_fog(d)/C_clear(d) = exp(-k d), visibility V = ln(20)/k (5 % contrast).

Every capture reads the drone's actual pose after the teleport and records it.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from swarmsar.sim.airsim_client import airsim, connect
from swarmsar.sim.scene import (CALIBRATION_PATH, FOREST_CLEARANCE_M, PARK_DISTANCE_M, GroundGrid,
                                SceneController)

DRONE = ""                    # set in main(): the sim's first vehicle ("" in ComputerVision mode)
SPOT = (12.0, 0.0)            # victim location (world NED, valley floor near the base)
FOG_DENSITIES = [0.0, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08]
FOG_DISTANCES = [10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0]
FOG_HELD_OUT = (15.0, 25.0, 35.0)   # measured but not fitted: checks the fit
TREE_OFFSETS = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0]
IR_IDS = [1, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 255]
SETTLE_S = 0.5
IR_WARM = 205                 # victims must read above the thermal detector's default threshold (200)


def grab(c, cam, types, fresh=True):
    """Images of ``types`` from ``cam``. AirSim keeps one capture per image type and the first
    one after anything changed can be stale, so by default one round is taken and discarded."""
    reqs = [airsim.ImageRequest(cam, t, False, False) for t in types]
    if fresh:
        c.simGetImages(reqs, vehicle_name=DRONE)
        time.sleep(0.15)
    imgs = [np.frombuffer(r.image_data_uint8, np.uint8).reshape(r.height, r.width, 3)[:, :, ::-1].copy()
            for r in c.simGetImages(reqs, vehicle_name=DRONE)]
    h, w = imgs[0].shape[:2]
    return [i if i.shape[:2] == (h, w) else cv2.resize(i, (w, h), interpolation=cv2.INTER_NEAREST) for i in imgs]


def teleport(c, x, y, z, yaw=0.0, pitch_cam=None, cam="0"):
    c.simSetVehiclePose(airsim.Pose(airsim.Vector3r(x, y, z), airsim.to_quaternion(0, 0, yaw)), True, DRONE)
    if pitch_cam is not None:
        c.simSetCameraPose(cam, airsim.Pose(airsim.Vector3r(0, 0, 0), airsim.to_quaternion(pitch_cam, 0, 0)), DRONE)
    time.sleep(SETTLE_S)
    p = c.simGetVehiclePose(DRONE).position
    return p.x_val, p.y_val, p.z_val


def put(c, grid, name, x, y, roll=0.0, yaw=0.0, dz=0.0):
    z = grid.z_at(x, y) or 0.0
    c.simSetObjectPose(name, airsim.Pose(airsim.Vector3r(x, y, z + dz), airsim.to_quaternion(0.0, roll, yaw)), True)


def tag(c, name, sid):
    c.simSetSegmentationObjectID(name, sid, True)
    time.sleep(SETTLE_S)


def diff_mask(c, cam, victim, sid, max_frac=0.2):
    """Victim pixels = where the segmentation changes when the victim's ID changes 0 -> sid."""
    tag(c, victim, 0)
    seg0, = grab(c, cam, [airsim.ImageType.Segmentation])
    tag(c, victim, sid)
    seg1, = grab(c, cam, [airsim.ImageType.Segmentation])
    m = np.any(seg0 != seg1, axis=2)
    if m.mean() > max_frac:                              # a victim never fills 20 % of these views
        raise RuntimeError(f"object mask covers {m.mean():.0%} of the frame: stale segmentation capture")
    return m


def measure_ir(c, grid, victim):
    gz = grid.z_at(*SPOT) or 0.0
    put(c, grid, victim, *SPOT)
    teleport(c, SPOT[0], SPOT[1], gz - 15.0)
    mask = diff_mask(c, "bottom_center", victim, 1)
    rows = []
    for sid in IR_IDS:
        tag(c, victim, sid)
        ir, = grab(c, "bottom_center", [airsim.ImageType.Infrared])
        ir = ir.max(axis=2)
        rows.append({"seg_id": sid, "victim_ir": float(ir[mask].mean()) if mask.any() else None,
                     "background_ir": float(ir[~mask].mean()), "victim_pixels": int(mask.sum())})
        print(f"  IR id={sid:3d}: victim {rows[-1]['victim_ir']}, background {rows[-1]['background_ir']:.1f}, "
              f"{rows[-1]['victim_pixels']} px")
    tag(c, victim, 0)
    return rows


def measure_tree_height(c, grid, tree, dist=40.0):
    """Side view: camera level at the trunk base height, ``dist`` m away; the tree's
    segmentation pixels give the angle to its top (pinhole model, 90 deg horizontal FOV)."""
    gz = grid.z_at(*SPOT) or 0.0
    put(c, grid, tree, *SPOT)
    cam_z = gz - 1.0
    teleport(c, SPOT[0] - dist, SPOT[1], cam_z, pitch_cam=0.0)
    tag(c, tree, 0)
    seg0, = grab(c, "0", [airsim.ImageType.Segmentation])
    tag(c, tree, 3)
    seg1, = grab(c, "0", [airsim.ImageType.Segmentation])
    tag(c, tree, 0)
    m = np.any(seg0 != seg1, axis=2)
    if not m.any():
        raise SystemExit("tree height: tree not found in the side view")
    rows = np.where(m.any(axis=1))[0]
    h_img, w_img = m.shape
    f_px = (w_img / 2) / math.tan(math.radians(45.0))
    top = math.atan2(h_img / 2 - rows.min(), f_px)          # angle above the optical axis
    h = 1.0 + dist * math.tan(top)                           # camera is 1 m above the trunk base
    print(f"  tree height {h:.1f} m (top row {rows.min()} of {h_img}, {m.sum()} px)")
    return h


def measure_trees(c, grid, victims, tree, alt):
    gz = grid.z_at(*SPOT) or 0.0
    rows = []
    for victim in victims:
        lying = victim.endswith("lying")
        put(c, grid, victim, *SPOT, roll=math.pi / 2 if lying else 0.0, dz=-0.15 if lying else 0.0)
        put(c, grid, tree, PARK_DISTANCE_M, PARK_DISTANCE_M)
        teleport(c, SPOT[0], SPOT[1], gz - alt)
        base = diff_mask(c, "bottom_center", victim, 1).sum()
        for r in TREE_OFFSETS:
            vals = []
            for a in (0.0, math.pi / 2, math.pi, 3 * math.pi / 2):
                put(c, grid, tree, SPOT[0] + r * math.cos(a), SPOT[1] + r * math.sin(a), yaw=a)
                teleport(c, SPOT[0], SPOT[1], gz - alt)
                vals.append(1.0 - diff_mask(c, "bottom_center", victim, 1).sum() / max(base, 1))
            rows.append({"victim": victim, "offset_m": r, "occlusion": float(np.mean(vals)),
                         "per_direction": [round(v, 3) for v in vals], "baseline_pixels": int(base)})
            print(f"  tree {victim} r={r} m: occlusion {np.mean(vals):.2f} (baseline {base} px)")
        put(c, grid, victim, PARK_DISTANCE_M, PARK_DISTANCE_M + 20)
        tag(c, victim, 0)
    put(c, grid, tree, PARK_DISTANCE_M, PARK_DISTANCE_M)
    return rows


def measure_fog(c, grid, victim, scene):
    """Koschmieder: an object's luminance fades to the fog colour,
    L(d) = L0 e^(-k d) + Linf (1 - e^(-k d)). L0 = target luminance at the same distance with
    fog off; Linf = fog colour = median luminance of the sky band at that density.
    The target is the dark Scots pine (``victim`` argument): the light-grey mannequin is
    almost as bright as the sky beyond ~10 m even without fog, so it cannot be used."""
    rows = []
    for d in FOG_DISTANCES:
        put(c, grid, victim, SPOT[0] + d, SPOT[1])
        gz = grid.z_at(*SPOT) or 0.0
        teleport(c, SPOT[0], SPOT[1], gz - 1.2, pitch_cam=0.0)     # camera at torso height, level
        scene.set_fog(0.0)
        time.sleep(1.0)
        mask = diff_mask(c, "0", victim, 1, max_frac=0.7)  # a near tree can fill much of the view
        if mask.sum() < 20:
            print(f"  fog d={d} m: victim too small ({mask.sum()} px), skipped")
            continue
        for f in FOG_DENSITIES:
            scene.set_fog(f)
            time.sleep(1.0)
            img, = grab(c, "0", [airsim.ImageType.Scene])
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(float)
            sky = gray[: gray.shape[0] // 8]                      # top band: sky / fog colour
            rows.append({"distance_m": d, "density": f, "victim_lum": float(gray[mask].mean()),
                         "fog_lum": float(np.median(sky)), "victim_pixels": int(mask.sum())})
        print(f"  fog d={d} m ({mask.sum()} px): " + ", ".join(
            f"{r['density']}:{r['victim_lum']:.0f}/{r['fog_lum']:.0f}" for r in rows if r["distance_m"] == d))
    scene.set_fog(0.0)
    put(c, grid, victim, PARK_DISTANCE_M, PARK_DISTANCE_M)
    tag(c, victim, 0)
    return rows


def fit_fog(rows, max_rms=4.0, max_target_lum=150.0):
    """Per density, fit Koschmieder with unknown fog colour Linf and extinction k:
    L_f(d) = Linf + (L0(d) - Linf) e^(-k d), over distances where the target mask is the
    pine (L0 <= ``max_target_lum``; brighter means the mask is mostly sky). Densities whose
    fit residual exceeds ``max_rms`` grey levels are rejected (there the fog colour is as dark
    as the pine and k cannot be identified)."""
    from scipy.optimize import least_squares
    l0 = {r["distance_m"]: r["victim_lum"] for r in rows if r["density"] == 0.0}
    good = sorted(d for d, v in l0.items() if v <= max_target_lum and d not in FOG_HELD_OUT)
    dens, vis, fits = [], [], []
    for f in sorted({r["density"] for r in rows} - {0.0}):
        pts = [(r["distance_m"], r["victim_lum"]) for r in rows if r["density"] == f and r["distance_m"] in good]
        if len(pts) < 3:
            continue
        d = np.array([p[0] for p in pts]); lum = np.array([p[1] for p in pts]); lum0 = np.array([l0[x] for x in d])
        res = least_squares(lambda x, lum0=lum0, d=d, lum=lum: x[0] + (lum0 - x[0]) * np.exp(-x[1] * d) - lum, [100.0, 0.01],
                            bounds=([0.0, 0.0], [255.0, 2.0]))
        linf, k = (float(v) for v in res.x)
        rms = float(math.sqrt(np.mean(res.fun ** 2)))
        ok = rms <= max_rms and 0 < k < 2.0
        ho = [(r["distance_m"], r["victim_lum"]) for r in rows if r["density"] == f
              and r["distance_m"] in FOG_HELD_OUT and l0.get(r["distance_m"], 999) <= max_target_lum]
        ho_err = [float(linf + (l0[x] - linf) * math.exp(-k * x) - y) for x, y in ho]
        fits.append({"density": f, "fog_lum": linf, "k_per_m": k, "rms": rms, "accepted": ok,
                     "held_out_rms": float(np.sqrt(np.mean(np.square(ho_err)))) if ho_err else None})
        if ok:
            dens.append(f)
            vis.append(math.log(20.0) / k)
    return {"density": dens, "visibility_m": vis, "fits": fits, "distances_m": good,
            "model": "koschmieder, fog colour fitted per density"}


def tree_curve(rows, alt):
    """Occlusion vs offset, averaged over poses/directions, restricted to the crown edge:
    from the largest offset that is still >= the plateau level outward. Inside the crown the
    value is not monotonic in the offset, so only the edge gives an invertible curve."""
    occ = {}
    for r in rows:
        occ.setdefault(r["offset_m"], []).append(r["occlusion"])
    offs = sorted(occ)
    mean = [float(np.mean(occ[o])) for o in offs]
    # edge starts at the last offset whose occlusion is >= 0.8 (inside the crown plateau)
    start = max((i for i, m in enumerate(mean) if m >= 0.8), default=0)
    return {"offset_m": offs[start:], "occlusion": mean[start:], "altitude_m": alt,
            "all_offsets_m": offs, "all_occlusion": mean,
            "note": "single Scots pine, seen straight down from tree top + clearance; edge segment only"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=CALIBRATION_PATH)
    ap.add_argument("--parts", nargs="+", default=["ir", "trees", "fog"], choices=["ir", "trees", "fog", "refit"],
                    help="measure only these parts and merge into the existing file; 'refit' refits fog from raw")
    ap.add_argument("--tree-offsets", type=float, nargs="+", default=None)
    args = ap.parse_args()
    if args.tree_offsets:
        TREE_OFFSETS[:] = args.tree_offsets
    if args.parts == ["refit"]:
        cal = json.loads(args.out.read_text())
        cal["fog"] = fit_fog(cal["raw"]["fog"])
        args.out.write_text(json.dumps(cal, indent=2))
        print("fog density -> visibility:", [(d, round(v, 1)) for d, v in zip(cal["fog"]["density"], cal["fog"]["visibility_m"], strict=False)])
        return
    global DRONE
    c = connect()
    if json.loads(c.getSettingsString()).get("SimMode") != "ComputerVision":
        raise SystemExit("start the build with unreal/settings/settings_capture_cv.json (ComputerVision mode)")
    grid = GroundGrid.load()
    scene = SceneController(c, grid)
    scene.set_time_of_day(12.0)
    scene.set_fog(0.0)
    scene.enable_occlusion()
    victims = scene.victim_actors
    for i, v in enumerate(victims):                                  # clear the area
        put(c, grid, v, PARK_DISTANCE_M, PARK_DISTANCE_M + 10 * i)
        c.simSetSegmentationObjectID(v, 0, True)
    standing = next(v for v in victims if v.endswith("standing"))
    lying = next(v for v in victims if v.endswith("lying"))
    tree = sorted(c.simListSceneObjects("ScenarioTree_.*"))[0]

    if args.parts == ["fog"]:
        cal = json.loads(args.out.read_text())
        rows = measure_fog(c, grid, tree, scene)
        cal["raw"]["fog"], cal["fog"] = rows, fit_fog(rows)
        cal["fog"]["measured"] = time.strftime("%Y-%m-%d %H:%M")
        args.out.write_text(json.dumps(cal, indent=2))
        for q in cal["fog"]["fits"]:
            print(f"FIT density {q['density']}: k={q['k_per_m']:.4f} V={math.log(20)/max(q['k_per_m'],1e-9):.0f} m "
                  f"rms={q['rms']:.1f} held-out rms={q['held_out_rms']} accepted={q['accepted']}")
        return
    if args.parts == ["trees"]:                     # re-measure the canopy edge only, merge
        cal = json.loads(args.out.read_text())
        print("Tree height ...")
        tree_h = measure_tree_height(c, grid, tree)
        alt = tree_h + FOREST_CLEARANCE_M
        print(f"Tree occlusion vs offset from {alt:.1f} m ...")
        rows = [r for r in cal["raw"]["tree"] if r["offset_m"] not in TREE_OFFSETS]
        rows += measure_trees(c, grid, [standing, lying], tree, alt)
        cal["raw"]["tree"] = rows
        cal.update(tree_height_m=tree_h, forest_capture_altitude_m=alt, tree_occlusion=tree_curve(rows, alt))
        args.out.write_text(json.dumps(cal, indent=2))
        print("tree offset -> occlusion:", list(zip(cal["tree_occlusion"]["offset_m"],
                                                    [round(v, 2) for v in cal["tree_occlusion"]["occlusion"]], strict=False)))
        return

    print("IR brightness vs segmentation ID ...")
    ir_rows = measure_ir(c, grid, standing)
    put(c, grid, standing, PARK_DISTANCE_M, PARK_DISTANCE_M)
    print("Tree height ...")
    tree_h = measure_tree_height(c, grid, tree)
    alt = tree_h + FOREST_CLEARANCE_M
    print(f"Tree occlusion vs offset from {alt:.1f} m ...")
    tree_rows = measure_trees(c, grid, [standing, lying], tree, alt)
    print("Fog contrast vs distance ...")
    fog_rows = measure_fog(c, grid, tree, scene)

    measured = [r for r in ir_rows if r["victim_ir"] is not None]
    if not measured:
        raise SystemExit("IR measurement failed: victim not found in the downward camera")
    hot = max(measured, key=lambda r: r["victim_ir"])
    # victims: lowest ID reading >= IR_WARM (warm body above the thermal detector threshold),
    # with room for one ID per victim below the hot-spot ID
    warm = [r for r in measured if r["victim_ir"] >= IR_WARM and r["seg_id"] + len(victims) <= hot["seg_id"]]
    if not warm:
        raise SystemExit("no segmentation ID gives a warm victim below the hot-spot ID")
    victim_base = min(warm, key=lambda r: r["seg_id"])["seg_id"]
    fog = fit_fog(fog_rows)
    if len(fog["density"]) < 2:
        raise SystemExit(f"fog fit failed: {fog}")
    cal = {
        "measured": time.strftime("%Y-%m-%d %H:%M"),
        "ir": {"seg_id": [r["seg_id"] for r in ir_rows], "ir_value": [r["victim_ir"] for r in ir_rows],
               "background_ir": float(np.mean([r["background_ir"] for r in ir_rows]))},
        "hot_spot_seg_id": int(hot["seg_id"]),
        "victim_seg_id_base": int(victim_base),
        "ir_warm_threshold": IR_WARM,
        "victim_ir_by_id": {str(r["seg_id"]): r["victim_ir"] for r in ir_rows},
        "tree_height_m": tree_h,
        "forest_capture_altitude_m": alt,
        "tree_occlusion": tree_curve(tree_rows, alt),
        "fog": fog,
        "raw": {"ir": ir_rows, "tree": tree_rows, "fog": fog_rows},
    }
    args.out.write_text(json.dumps(cal, indent=2))
    print(f"wrote {args.out}")
    print("fog density -> visibility:", [(d, round(v, 1)) for d, v in zip(fog["density"], fog["visibility_m"], strict=False)])
    print("tree offset -> occlusion:", [(o, round(v, 2)) for o, v in zip(cal["tree_occlusion"]["offset_m"],
                                                                        cal["tree_occlusion"]["occlusion"], strict=False)])
    print("hot-spot seg id:", cal["hot_spot_seg_id"], "IR", round(hot["victim_ir"], 1),
          "| victim seg id base:", victim_base)


if __name__ == "__main__":
    main()

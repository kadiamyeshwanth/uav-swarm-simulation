"""Measure the scenario mappings in the running SwarmSAR build -> unreal/maps/scenario_calibration.json.

Start the packaged build first (``powershell -File scripts\\launch_demo.ps1 -Drones 1``), then:

    python scripts/calibrate_scenarios.py

Measures (nothing is assumed):
  ir              mean infrared pixel value of a victim tagged with each segmentation ID
                  (downward camera, 15 m) -> picks the "hot spot" ID: hottest non-victim ID.
  tree_occlusion  fraction of a victim's pixels hidden in the downward segmentation image
                  from 25 m when a Scots pine stands at horizontal offset r (0-8 m),
                  averaged over poses and directions.
  fog             contrast of a standing victim against its surroundings in the forward
                  camera at distances 5-80 m for each AirSim fog density; fits
                  C_fog(d) / C_clear(d) = exp(-k d) and reports meteorological visibility
                  V = ln(20) / k (5 % contrast threshold, as in configs/scenarios.yaml).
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
from swarmsar.sim.scene import CALIBRATION_PATH, GroundGrid, SceneController, VICTIM_SEG_ID_BASE

DRONE = "Drone1"
SPOT = (12.0, 0.0)            # victim location (world NED, near the base on the valley floor)
FOG_DENSITIES = [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
FOG_DISTANCES = [5.0, 10.0, 20.0, 40.0, 80.0]
TREE_OFFSETS = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
IR_IDS = [1, 25, 50, 75, 100, 125, 150, 175, 200, 225, 255]


def grab(c, cam, types):
    reqs = [airsim.ImageRequest(cam, t, False, False) for t in types]
    out = []
    for r in c.simGetImages(reqs, vehicle_name=DRONE):
        out.append(np.frombuffer(r.image_data_uint8, np.uint8).reshape(r.height, r.width, 3)[:, :, ::-1].copy())
    return out


def teleport(c, x, y, z, yaw=0.0):
    c.simSetVehiclePose(airsim.Pose(airsim.Vector3r(x, y, z), airsim.to_quaternion(0, 0, yaw)), True, DRONE)
    c.hoverAsync(vehicle_name=DRONE)
    time.sleep(0.8)


def victim_mask(seg, background):
    """Pixels whose segmentation colour differs from the background colour."""
    return np.any(np.abs(seg.astype(int) - np.asarray(background, int)) > 8, axis=2)


def put(c, grid, name, x, y, roll=0.0, yaw=0.0, dz=0.0):
    z = grid.z_at(x, y) or 0.0
    c.simSetObjectPose(name, airsim.Pose(airsim.Vector3r(x, y, z + dz), airsim.to_quaternion(0.0, roll, yaw)), True)


def measure_ir(c, grid, victim):
    put(c, grid, victim, *SPOT)
    gz = grid.z_at(*SPOT) or 0.0
    teleport(c, SPOT[0], SPOT[1], gz - 15.0)
    c.simSetSegmentationObjectID(victim, 0, True)
    bg_seg, = grab(c, "bottom_center", [airsim.ImageType.Segmentation])
    bg_col = np.median(bg_seg.reshape(-1, 3), axis=0)
    c.simSetSegmentationObjectID(victim, 1, True)
    seg, = grab(c, "bottom_center", [airsim.ImageType.Segmentation])
    mask = victim_mask(seg, bg_col)
    rows = []
    for sid in IR_IDS:
        c.simSetSegmentationObjectID(victim, sid, True)
        time.sleep(0.3)
        ir, = grab(c, "bottom_center", [airsim.ImageType.Infrared])
        ir = ir.max(axis=2)
        m = cv2.resize(mask.astype(np.uint8), (ir.shape[1], ir.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        rows.append({"seg_id": sid, "victim_ir": float(ir[m].mean()) if m.any() else None,
                     "background_ir": float(ir[~m].mean()), "victim_pixels": int(m.sum())})
        print(f"  IR id={sid:3d}: victim {rows[-1]['victim_ir']}, background {rows[-1]['background_ir']:.1f}")
    return rows


def measure_trees(c, grid, victims, tree):
    gz = grid.z_at(*SPOT) or 0.0
    teleport(c, SPOT[0], SPOT[1], gz - 25.0)
    rows = []
    for victim in victims:
        lying = victim.endswith("lying")
        put(c, grid, victim, *SPOT, roll=math.pi / 2 if lying else 0.0, dz=-0.15 if lying else 0.0)
        c.simSetSegmentationObjectID(victim, 1, True)
        put(c, grid, tree, 5000.0, 5000.0)  # tree away: baseline
        time.sleep(0.5)
        seg0, = grab(c, "bottom_center", [airsim.ImageType.Segmentation])
        bg_col = np.median(seg0.reshape(-1, 3), axis=0)
        base = victim_mask(seg0, bg_col).sum()
        for r in TREE_OFFSETS:
            vals = []
            for a in (0.0, math.pi / 2, math.pi, 3 * math.pi / 2):
                put(c, grid, tree, SPOT[0] + r * math.cos(a), SPOT[1] + r * math.sin(a), yaw=a)
                time.sleep(0.4)
                seg, = grab(c, "bottom_center", [airsim.ImageType.Segmentation])
                vals.append(1.0 - victim_mask(seg, bg_col).sum() / max(base, 1))
            rows.append({"victim": victim, "offset_m": r, "occlusion": float(np.mean(vals)),
                         "baseline_pixels": int(base)})
            print(f"  tree {victim} r={r} m: occlusion {np.mean(vals):.2f} (baseline {base} px)")
        put(c, grid, victim, 5000.0, 5100.0)
        c.simSetSegmentationObjectID(victim, 0, True)
    put(c, grid, tree, 5000.0, 5000.0)
    return rows


def measure_fog(c, grid, victim, scene):
    standing = victim
    c.simSetSegmentationObjectID(standing, 1, True)
    gz0 = grid.z_at(0.0, 0.0) or 0.0
    rows = []
    for d in FOG_DISTANCES:
        put(c, grid, standing, d, 0.0)
        teleport(c, 0.0, 0.0, (grid.z_at(d, 0.0) or gz0) - 1.0)  # camera ~1 m up, level with the torso
        for f in FOG_DENSITIES:
            scene.set_fog(f)
            time.sleep(1.0)
            scene_img, seg = grab(c, "0", [airsim.ImageType.Scene, airsim.ImageType.Segmentation])
            bg_col = np.median(seg.reshape(-1, 3), axis=0)
            m = victim_mask(seg, bg_col)
            m = cv2.resize(m.astype(np.uint8), (scene_img.shape[1], scene_img.shape[0]),
                           interpolation=cv2.INTER_NEAREST) > 0
            gray = cv2.cvtColor(scene_img, cv2.COLOR_RGB2GRAY).astype(float)
            if m.sum() < 4:
                rows.append({"distance_m": d, "density": f, "contrast": None})
                continue
            ring = cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            ring &= ~m
            lo, lb = gray[m].mean(), gray[ring].mean()
            rows.append({"distance_m": d, "density": f, "contrast": abs(lo - lb) / max(lb, 1.0),
                         "victim_pixels": int(m.sum())})
        print(f"  fog d={d} m: " + ", ".join(f"{r['density']}:{r['contrast'] if r['contrast'] is None else round(r['contrast'], 3)}"
                                             for r in rows if r["distance_m"] == d))
    scene.set_fog(0.0)
    put(c, grid, standing, 5000.0, 5200.0)
    c.simSetSegmentationObjectID(standing, 0, True)
    return rows


def fit_fog(rows):
    clear = {r["distance_m"]: r["contrast"] for r in rows if r["density"] == 0.0 and r["contrast"]}
    dens, vis = [], []
    for f in FOG_DENSITIES[1:]:
        xs, ys = [], []
        for r in rows:
            c0 = clear.get(r["distance_m"])
            if r["density"] == f and c0 and r["contrast"] is not None:
                ratio = max(r["contrast"] / c0, 1e-4)
                xs.append(r["distance_m"])
                ys.append(-math.log(min(ratio, 1.0)))
        if len(xs) < 2:
            continue
        k = float(np.dot(xs, ys) / np.dot(xs, xs))   # least squares through the origin
        if k > 0:
            dens.append(f)
            vis.append(math.log(20.0) / k)
    return {"density": dens, "visibility_m": vis}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=CALIBRATION_PATH)
    args = ap.parse_args()
    c = connect()
    c.enableApiControl(True, DRONE)
    c.armDisarm(True, DRONE)
    c.takeoffAsync(vehicle_name=DRONE).join()
    grid = GroundGrid.load()
    scene = SceneController(c, grid)
    scene.set_time_of_day(12.0)
    scene.set_fog(0.0)
    victims = scene.victim_actors
    standing = next(v for v in victims if v.endswith("standing"))
    lying = next(v for v in victims if v.endswith("lying"))
    for v in victims:                                    # clear the area
        put(c, grid, v, 5000.0, 5000.0 + 10 * victims.index(v))
        c.simSetSegmentationObjectID(v, 0, True)
    tree = sorted(c.simListSceneObjects("ScenarioTree_.*"))[0]

    print("IR brightness vs segmentation ID ...")
    ir_rows = measure_ir(c, grid, standing)
    put(c, grid, standing, 5000.0, 5000.0)
    print("Tree occlusion vs offset ...")
    tree_rows = measure_trees(c, grid, [standing, lying], tree)
    print("Fog contrast vs distance ...")
    fog_rows = measure_fog(c, grid, standing, scene)

    victim_ids = set(range(VICTIM_SEG_ID_BASE, VICTIM_SEG_ID_BASE + len(victims)))
    usable = [r for r in ir_rows if r["victim_ir"] is not None and r["seg_id"] not in victim_ids]
    hot = max(usable, key=lambda r: r["victim_ir"])
    occ = {}
    for r in tree_rows:
        occ.setdefault(r["offset_m"], []).append(r["occlusion"])
    cal = {
        "measured": time.strftime("%Y-%m-%d %H:%M"),
        "ir": {"seg_id": [r["seg_id"] for r in ir_rows], "ir_value": [r["victim_ir"] for r in ir_rows],
               "background_ir": float(np.mean([r["background_ir"] for r in ir_rows]))},
        "hot_spot_seg_id": int(hot["seg_id"]),
        "tree_occlusion": {"offset_m": sorted(occ), "occlusion": [float(np.mean(occ[k])) for k in sorted(occ)]},
        "fog": fit_fog(fog_rows),
        "raw": {"ir": ir_rows, "tree": tree_rows, "fog": fog_rows},
    }
    args.out.write_text(json.dumps(cal, indent=2))
    print(f"wrote {args.out}")
    print("fog density -> visibility:", list(zip(cal["fog"]["density"], [round(v, 1) for v in cal["fog"]["visibility_m"]])))
    print("tree offset -> occlusion:", list(zip(cal["tree_occlusion"]["offset_m"],
                                                [round(v, 2) for v in cal["tree_occlusion"]["occlusion"]])))
    print("hot-spot seg id:", cal["hot_spot_seg_id"], "IR", round(hot["victim_ir"], 1))
    c.landAsync(vehicle_name=DRONE)


if __name__ == "__main__":
    main()

"""Capture vision measurement frames per disaster scenario in the running SwarmSAR build.

Start the packaged build (``powershell -File scripts\\launch_demo.ps1 -Drones 1``), then:

    python scripts/capture_scenario_frames.py --scenarios clear forest smoke night fire

For each scenario and episode, ``SceneController.apply_scenario`` builds the scene around one
victim (fog, time of day, pose, canopy trees, fire, hot spots). The drone then hovers at
``--alt`` metres above the victim's ground at each horizontal distance in ``--distances``,
on a random bearing, with the forward camera aimed at the victim (gimbal pitch), and saves
scene / segmentation / infrared frames in the format of ``swarmsar/perception/vision/dataset.py``.

Output: ``outputs/vision/scenarios/<name>/`` with ``<stem>_scene.png``, ``_seg.png``, ``_ir.png``,
``_meta.json``, ``id_color_map.json`` and ``frames.csv`` (frame, distance_m, occlusion,
hotspot_distance_m) as read by ``scripts/fit_scenario_models.py``.

The scene ground truth (victim position, occlusion target, hot spots) only builds the scene
and labels the frames; detection never sees it.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from swarmsar import paths
from swarmsar.perception.vision.dataset import save_id_color_map, save_sample
from swarmsar.sim.airsim_client import airsim, connect
from swarmsar.env.scenarios import load_specs
from swarmsar.sim.scene import GroundGrid, SceneController, load_calibration, sample_ground_positions

DRONE, CAM = "", "0"            # ComputerVision mode: the default camera rig
SCENARIOS = ("clear", "forest", "smoke", "night", "fire")


def grab(c):
    reqs = [airsim.ImageRequest(CAM, airsim.ImageType.Scene, False, False),
            airsim.ImageRequest(CAM, airsim.ImageType.Segmentation, False, False),
            airsim.ImageRequest(CAM, airsim.ImageType.Infrared, False, False)]
    imgs = [np.frombuffer(r.image_data_uint8, np.uint8).reshape(r.height, r.width, 3)[:, :, ::-1].copy()
            for r in c.simGetImages(reqs, vehicle_name=DRONE)]
    scene, seg, ir = imgs
    h, w = scene.shape[:2]          # segmentation/IR may come back smaller: same camera, same FOV
    seg = cv2.resize(seg, (w, h), interpolation=cv2.INTER_NEAREST)
    ir = cv2.resize(ir, (w, h), interpolation=cv2.INTER_NEAREST)
    return scene, seg, ir


def victim_colour(c, victim, seg_id):
    """Segmentation colour AirSim uses for ``seg_id`` (measured: tag on/off, diff the images)."""
    c.simSetSegmentationObjectID(victim, 0, True)
    time.sleep(0.3)
    grab(c)                                              # discard: stale capture after a change
    _, seg0, _ = grab(c)
    c.simSetSegmentationObjectID(victim, seg_id, True)
    time.sleep(0.3)
    grab(c)
    _, seg1, _ = grab(c)
    diff = np.any(seg0 != seg1, axis=2)
    if not diff.any():
        return None
    col = [int(v) for v in np.median(seg1[diff], axis=0)]
    background = [int(v) for v in np.median(seg0.reshape(-1, 3), axis=0)]
    return None if col == background else col           # a stale frame yields the background colour


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=SCENARIOS)
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--distances", type=float, nargs="+", default=[0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60])
    ap.add_argument("--alt", type=float, default=25.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=paths.output_root() / "vision" / "scenarios")
    args = ap.parse_args()

    c = connect()
    if json.loads(c.getSettingsString()).get("SimMode") != "ComputerVision":
        raise SystemExit("start the build with unreal/settings/settings_capture_cv.json (ComputerVision mode)")
    grid = GroundGrid.load()
    scene = SceneController(c, grid)

    cal = load_calibration()
    specs = load_specs()
    for name in args.scenarios:
        rng = np.random.default_rng(args.seed)
        # with trees in the scene, fly above the measured tree tops (else the crown fills the view)
        trees = specs[name].get("tree_cover", "none") != "none"
        alt = max(args.alt, float(cal["forest_capture_altitude_m"])) if trees else args.alt
        folder = args.out / name
        folder.mkdir(parents=True, exist_ok=True)
        colours, rows, t0 = {}, [], time.time()
        for ep in range(args.episodes):
            (vx, vy), = sample_ground_positions(grid, 1, (20.0, 120.0), rng)
            info = scene.apply_scenario(name, rng, victims=[(vx, vy)])
            v = info["victims"][0]
            gz = grid.z_at(vx, vy) or 0.0
            if v["seg_id"] not in colours:
                c.simSetVehiclePose(airsim.Pose(airsim.Vector3r(vx, vy, gz - alt), airsim.to_quaternion(0, 0, 0)),
                                    True, DRONE)
                c.simSetCameraPose(CAM, airsim.Pose(airsim.Vector3r(0, 0, 0), airsim.to_quaternion(-math.pi / 2, 0, 0)),
                                   vehicle_name=DRONE)
                time.sleep(0.8)
                col = victim_colour(c, v["actor"], v["seg_id"])
                if col is not None:
                    colours[v["seg_id"]] = col
            for d in args.distances:
                b = rng.uniform(0, 2 * math.pi)
                dx, dy = vx - d * math.cos(b), vy - d * math.sin(b)
                yaw = math.atan2(vy - dy, vx - dx)
                pitch = -math.atan2(alt, max(d, 1e-3))               # aim the camera at the victim
                c.simSetVehiclePose(airsim.Pose(airsim.Vector3r(dx, dy, gz - alt),
                                                airsim.to_quaternion(0, 0, yaw)), True, DRONE)
                c.simSetCameraPose(CAM, airsim.Pose(airsim.Vector3r(0, 0, 0), airsim.to_quaternion(pitch, 0, 0)),
                                   vehicle_name=DRONE)
                time.sleep(0.5)
                grab(c)                                            # discard: first frame after a move can be stale
                img, seg, ir = grab(c)
                p = c.simGetVehiclePose(DRONE).position          # actual pose (teleport + hover drift)
                dx, dy, d_true = p.x_val, p.y_val, math.hypot(vx - p.x_val, vy - p.y_val)
                stem = f"{name}_e{ep:02d}_d{int(d):02d}"
                hot_d = min((math.hypot(h["x"] - dx, h["y"] - dy) for h in info["hot_spots"]), default=None)
                meta = {"scenario": name, "episode": ep, "distance_m": round(d_true, 2), "distance_target_m": d,
                        "altitude_m": round(gz - p.z_val, 2),
                        "camera_pitch_deg": math.degrees(pitch), "victim_pose": v["pose"],
                        "occlusion": v["occlusion_target"], "victim_seg_id": v["seg_id"],
                        "hotspot_distance_m": hot_d, "fog_density": info["fog_density"],
                        "id_color_map": {str(v["seg_id"]): colours.get(v["seg_id"])} if v["seg_id"] in colours else {}}
                save_sample(folder, stem, img, seg, ir, meta)
                rows.append({"frame": stem, "distance_m": round(d_true, 2), "occlusion": v["occlusion_target"],
                             "hotspot_distance_m": "" if hot_d is None else round(hot_d, 2)})
            print(f"  {name} episode {ep + 1}/{args.episodes}: {len(rows)} frames, {time.time() - t0:.0f}s")
        save_id_color_map(folder, colours)
        with open(folder / "frames.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["frame", "distance_m", "occlusion", "hotspot_distance_m"])
            w.writeheader()
            w.writerows(rows)
        (folder / "capture_info.json").write_text(json.dumps(
            {"scenario": name, "episodes": args.episodes, "distances_m": args.distances, "altitude_m": alt,
             "seed": args.seed, "frames": len(rows), "victim_colours": colours}, indent=2))
        print(f"{name}: {len(rows)} frames -> {folder}")
    scene.set_fog(0.0)


if __name__ == "__main__":
    main()

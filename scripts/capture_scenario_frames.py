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
from swarmsar.sim.scene import PARK_DISTANCE_M, GroundGrid, SceneController, load_calibration, sample_ground_positions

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


def victim_px(seg, col):
    return int(np.all(np.abs(seg.astype(int) - np.asarray(col)) <= 3, axis=2).sum())


def move(c, grid, name, x, y, yaw):
    c.simSetObjectPose(name, airsim.Pose(airsim.Vector3r(x, y, grid.z_at(x, y) or 0.0),
                                         airsim.to_quaternion(0, 0, yaw)), True)


MIN_FREE_RAM_GB = 2.0


def wait_for_ram(limit_s=3600.0):
    """Pause while Windows is short of RAM: a swapped-out game returns stale images (2026-11-22:
    free RAM 0.4 GB, scenes 5-10x slower, frames discarded)."""
    import ctypes

    class Mem(ctypes.Structure):
        _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (k, ctypes.c_ulonglong) for k in ("total", "free", "tp", "ap", "tv", "av", "ext")]

    t0 = time.time()
    while True:
        m = Mem()
        m.n = ctypes.sizeof(Mem)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        free = m.free / 2 ** 30
        if free >= MIN_FREE_RAM_GB:
            return
        if time.time() - t0 > limit_s:
            raise SystemExit(f"free RAM stayed below {MIN_FREE_RAM_GB} GB ({free:.1f} GB); stopped before bad frames")
        time.sleep(15)


def settled(c, tries=8):
    """A capture accepted only when two consecutive segmentation images agree (up to the idle
    animation: < 0.05 % of pixels). Guards against stale frames; it cannot prove freshness."""
    grab(c)                                    # discard: captures can be stale after a change
    prev = grab(c)
    for _ in range(tries):
        cur = grab(c)
        if np.any(prev[1] != cur[1], axis=2).mean() < 5e-4:
            return cur
        prev = cur
        time.sleep(0.3)
    raise RuntimeError("segmentation did not settle: the game is too slow to trust its images")


def unblocked_px(c, grid, col, trees):
    """Victim pixels from the current pose with the scenario's pool trees parked (then restored)."""
    for t in trees:
        move(c, grid, t["actor"], PARK_DISTANCE_M, -PARK_DISTANCE_M, 0.0)
    time.sleep(0.3)
    px = victim_px(settled(c)[1], col)
    for t in trees:
        move(c, grid, t["actor"], t["x"], t["y"], t["yaw"])
    time.sleep(0.3)
    return px


def aim(c, x, y, z, yaw, pitch):
    c.simSetVehiclePose(airsim.Pose(airsim.Vector3r(x, y, z), airsim.to_quaternion(0, 0, yaw)), True, DRONE)
    c.simSetCameraPose(CAM, airsim.Pose(airsim.Vector3r(0, 0, 0), airsim.to_quaternion(pitch, 0, 0)),
                       vehicle_name=DRONE)
    time.sleep(0.5)


def build_occlusion(c, grid, info, col, spec, vx, vy, gz, alt, rng, max_tries=20):
    """Re-place the canopy tree until the MEASURED straight-down occlusion (the definition in
    scenarios.yaml) is in the scenario's range. Returns (measured, tries, in_range)."""
    lo, hi = (float(v) for v in spec["victim_occlusion"])
    aim(c, vx, vy, gz - alt, 0.0, -math.pi / 2)
    base = unblocked_px(c, grid, col, info["trees"])
    if base < 20:
        return None, 0, False
    canopy = [t for t in info["trees"] if t["canopy"]]
    occ = None
    for n in range(1, max_tries + 1):
        occ = 1.0 - victim_px(settled(c)[1], col) / base
        ok = lo - 0.02 <= occ <= hi + 0.02
        if ok or not canopy:
            return occ, n, ok
        t = canopy[0]
        off, a = rng.uniform(0.0, 9.0), rng.uniform(0, 2 * math.pi)
        t.update(x=vx + off * math.cos(a), y=vy + off * math.sin(a), yaw=float(rng.uniform(-math.pi, math.pi)))
        move(c, grid, t["actor"], t["x"], t["y"], t["yaw"])
        time.sleep(0.3)
    return occ, max_tries, False


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=SCENARIOS)
    ap.add_argument("--episodes", type=int, default=48, help="independent scenes per scenario")
    ap.add_argument("--distances", type=float, nargs="+", default=[0, 10, 20, 30, 40, 50, 60])
    ap.add_argument("--alt", type=float, default=25.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=paths.output_root() / "vision" / "scenarios")
    args = ap.parse_args()
    c = connect()
    if json.loads(c.getSettingsString()).get("SimMode") != "ComputerVision":
        raise SystemExit("start the build with unreal/settings/settings_capture_cv.json (ComputerVision mode)")
    grid, cal, specs = GroundGrid.load(), load_calibration(), load_specs()
    scene = SceneController(c, grid)
    for name in args.scenarios:
        spec = specs[name]
        if float(spec["visibility_m"]) < 2000.0:
            raise SystemExit(f"{name}: no valid fog calibration (see unreal/SETUP.md section 11)")
        rng = np.random.default_rng([args.seed, SCENARIOS.index(name)])   # own seed per scenario
        has_trees = spec.get("tree_cover", "none") != "none"
        alt = max(args.alt, float(cal["forest_capture_altitude_m"])) if has_trees else args.alt
        folder = args.out / name
        folder.mkdir(parents=True, exist_ok=True)
        rows, scenes, col, t0 = [], [], None, time.time()
        for ep in range(args.episodes):
            wait_for_ram()
            (vx, vy), = sample_ground_positions(grid, 1, (20.0, 120.0), rng)
            info = scene.apply_scenario(name, rng, victims=[(vx, vy)])
            v, gz, trees = info["victims"][0], grid.z_at(vx, vy) or 0.0, info["trees"]
            if col is None:                    # palette colour of this ID, straight down, trees parked
                for t in trees:
                    move(c, grid, t["actor"], PARK_DISTANCE_M, -PARK_DISTANCE_M, 0.0)
                aim(c, vx, vy, gz - args.alt, 0.0, -math.pi / 2)
                col = victim_colour(c, v["actor"], v["seg_id"])
                if col is None:
                    raise SystemExit("could not measure the victim's segmentation colour")
                for t in trees:
                    move(c, grid, t["actor"], t["x"], t["y"], t["yaw"])
            occ_down, tries, ok = build_occlusion(c, grid, info, col, spec, vx, vy, gz, alt, rng)
            scenes.append({"episode": ep, "victim": [vx, vy], "pose": v["pose"],
                           "occlusion_down_measured": occ_down, "tries": tries, "in_range": ok})
            for d in args.distances:
                b = rng.uniform(0, 2 * math.pi)
                px, py = vx - d * math.cos(b), vy - d * math.sin(b)
                aim(c, px, py, gz - alt, math.atan2(vy - py, vx - px), -math.atan2(alt, max(d, 1e-3)))
                img, seg, ir = settled(c)
                p = c.simGetVehiclePose(DRONE).position
                d_true = math.hypot(vx - p.x_val, vy - p.y_val)
                n_vis = victim_px(seg, col)
                n_free = unblocked_px(c, grid, col, trees) if trees else n_vis
                occ = float(np.clip(1.0 - n_vis / n_free, 0.0, 1.0)) if n_free >= 10 else None
                hot = min((math.hypot(h["x"] - p.x_val, h["y"] - p.y_val) for h in info["hot_spots"]), default=None)
                stem = f"{name}_e{ep:02d}_d{int(d):02d}"
                save_sample(folder, stem, img, seg, ir, {
                    "scenario": name, "episode": ep, "distance_m": round(d_true, 2), "distance_target_m": d,
                    "altitude_m": round(gz - p.z_val, 2), "victim_pose": v["pose"], "victim_seg_id": v["seg_id"],
                    "victim_px": n_vis, "victim_px_without_pool_trees": n_free, "occlusion_measured": occ,
                    "occlusion_down_measured": occ_down, "hotspot_distance_m": hot,
                    "id_color_map": {str(v["seg_id"]): col}})
                rows.append({"frame": stem, "scene": ep, "distance_m": round(d_true, 2),
                             "occlusion": "" if occ is None else round(occ, 4),
                             "hotspot_distance_m": "" if hot is None else round(hot, 2),
                             "victim_px": n_vis, "victim_px_unblocked": n_free})
            shown = "n/a" if occ_down is None else round(occ_down, 2)
            print(f"  {name} scene {ep + 1}/{args.episodes}: down-occlusion {shown} "
                  f"({tries} tries, in range {ok}), {time.time() - t0:.0f}s")
        save_id_color_map(folder, {v["seg_id"]: col})
        with open(folder / "frames.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        (folder / "capture_info.json").write_text(json.dumps({
            "scenario": name, "seed": [args.seed, SCENARIOS.index(name)], "scenes": scenes,
            "distances_m": args.distances, "altitude_m": alt, "frames": len(rows),
            "occlusion": "measured per frame (paired, pool trees parked)"}, indent=2))
        print(f"{name}: {len(rows)} frames -> {folder}")


if __name__ == "__main__":
    main()

"""Save RGB / segmentation / IR screenshots of every disaster scenario -> unreal/screenshots/scenarios/.

Start the build in ComputerVision mode (``scripts\\launch_capture.ps1``), then:

    python scripts/scenario_screenshots.py

Per scenario: ``<name>_close_{rgb,seg,ir}.png`` (camera 20 m from a victim at the capture
altitude, aimed at it) and ``<name>_overview_{rgb,seg,ir}.png`` (70 m up, 45 deg down,
showing the victims, trees, fire/smoke and hot spots around them).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from swarmsar.env.scenarios import load_specs
from swarmsar.sim.airsim_client import airsim, connect
from swarmsar.sim.scene import GroundGrid, SceneController, load_calibration, sample_ground_positions

OUT = Path(__file__).resolve().parent.parent / "unreal" / "screenshots" / "scenarios"
CAM, VEH = "0", ""


def shoot(c, stem):
    reqs = [airsim.ImageRequest(CAM, t, False, False)
            for t in (airsim.ImageType.Scene, airsim.ImageType.Segmentation, airsim.ImageType.Infrared)]
    c.simGetImages(reqs, vehicle_name=VEH)            # discard stale captures
    time.sleep(0.2)
    for r, tag in zip(c.simGetImages(reqs, vehicle_name=VEH), ("rgb", "seg", "ir"), strict=False):
        img = np.frombuffer(r.image_data_uint8, np.uint8).reshape(r.height, r.width, 3)
        cv2.imwrite(str(OUT / f"{stem}_{tag}.png"), img)


def look(c, x, y, z, yaw, pitch):
    c.simSetVehiclePose(airsim.Pose(airsim.Vector3r(x, y, z), airsim.to_quaternion(0, 0, yaw)), True, VEH)
    c.simSetCameraPose(CAM, airsim.Pose(airsim.Vector3r(0, 0, 0), airsim.to_quaternion(pitch, 0, 0)), vehicle_name=VEH)
    time.sleep(1.5)                                    # let fog/particles settle


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    c = connect()
    if json.loads(c.getSettingsString()).get("SimMode") != "ComputerVision":
        raise SystemExit("start the build with unreal/settings/settings_capture_cv.json (ComputerVision mode)")
    grid, cal, specs = GroundGrid.load(), load_calibration(), load_specs()
    scene = SceneController(c, grid)
    summary = {}
    for name in ("clear", "forest", "smoke", "night", "fire"):
        rng = np.random.default_rng(7)
        victims = sample_ground_positions(grid, 3, (30.0, 70.0), rng)
        info = scene.apply_scenario(name, rng, victims=victims)
        trees = specs[name].get("tree_cover", "none") != "none"
        alt = float(cal["forest_capture_altitude_m"]) if trees else 25.0
        vx, vy = victims[0]
        gz = grid.z_at(vx, vy) or 0.0
        look(c, vx - 20.0, vy, gz - alt, 0.0, -math.atan2(alt, 20.0))
        shoot(c, f"{name}_close")
        cx, cy = np.mean([v[0] for v in victims]), np.mean([v[1] for v in victims])
        look(c, cx - 70.0, cy, (grid.z_at(cx, cy) or 0.0) - 70.0, 0.0, -math.radians(45))
        shoot(c, f"{name}_overview")
        summary[name] = {k: info[k] for k in ("fog_density", "fires", "hot_spots")}
        summary[name]["victims"] = [{k: v[k] for k in ("pose", "occlusion_target", "seg_id")} for v in info["victims"]]
        print(f"{name}: fog {info['fog_density']:.3f}, {len(info['fires'])} fires, {len(info['hot_spots'])} hot spots, "
              f"victims {[(v['pose'], round(v['occlusion_target'], 2)) for v in info['victims']]}")
    scene.set_fog(0.0)
    (OUT / "scenarios.json").write_text(json.dumps(summary, indent=2))
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()

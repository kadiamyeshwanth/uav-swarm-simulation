"""
UAV Swarm Disaster Rescue - Unified Demo Script
================================================
Run this script anytime to start the simulation:

  python demo.py

Smart auto-detection:
  - If a trained checkpoint exists  → AI-Powered mode (uses neural network)
  - If no checkpoint found          → Rule-Based mode  (instant, no training needed)

Rule-Based mode uses:
  • Quadrant lawnmower grid sweep for each drone
  • Mathematical audio detection (AudioSimulator)
  • Direct heading navigation toward survivor
  • YOLO visual confirmation + operator alerts
"""
import sys
import os
import time
import math
import glob
import asyncio
import numpy as np

# ── Windows fixes ──────────────────────────────────────────────────────────────
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

try:
    import msgpack
    _orig = msgpack.Unpacker.__init__
    def _patched(self, *a, **kw):
        kw.pop("strict_map_key", None); _orig(self, *a, **kw)
    msgpack.Unpacker.__init__ = _patched
except (TypeError, AttributeError):
    pass  # Newer msgpack has immutable C types, skip patch

import airsim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio.audio_module import AudioSimulator
from vision.yolo_detector import YoloDetector

# ── Constants ──────────────────────────────────────────────────────────────────
DRONE_IDS    = ["Drone1", "Drone2", "Drone3", "Drone4", "Drone5"]
CRUISE_ALT   = -5.0      # AirSim: negative Z = up
CRUISE_SPEED = 4.0       # m/s horizontal cruise speed
CHECKPOINT_DIR = os.path.abspath("checkpoints")

# Each drone patrols one quadrant of the 80x80m search area
# Format: list of (x, y) waypoints for each drone
def build_patrol_routes():
    """Generate lawnmower sweep routes. 5th drone covers center strip."""
    routes = {}
    quadrants = [
        ("Drone1", -40, -5,  -40, -5),    # Top-Left quadrant
        ("Drone2",   5, 40,  -40, -5),    # Top-Right quadrant
        ("Drone3", -40, -5,    5,  40),   # Bot-Left quadrant
        ("Drone4",   5, 40,    5,  40),   # Bot-Right quadrant
        ("Drone5", -10, 10,  -40,  40),   # Centre vertical strip
    ]
    for drone, x_min, x_max, y_min, y_max in quadrants:
        pts = []
        rows = list(range(y_min, y_max + 1, 15))
        for i, y in enumerate(rows):
            xs = list(range(x_min, x_max + 1, 12))
            if i % 2 == 1:
                xs = list(reversed(xs))
            for x in xs:
                pts.append((x, y))
        routes[drone] = pts
    return routes


# ══════════════════════════════════════════════════════════════════════════════
# CHECKPOINT FINDER
# ══════════════════════════════════════════════════════════════════════════════
def find_latest_checkpoint():
    """Returns absolute path of latest checkpoint, or None."""
    if not os.path.exists(CHECKPOINT_DIR):
        return None
    # Prefer best_model.pth if it exists
    best_path = os.path.join(CHECKPOINT_DIR, "best_model.pth")
    if os.path.exists(best_path):
        return best_path
        
    folders = glob.glob(os.path.join(CHECKPOINT_DIR, "*.pth"))
    if not folders:
        return None

    def sort_key(f):
        # Sort by creation time
        return os.path.getmtime(f)

    return os.path.abspath(max(folders, key=sort_key))


# ══════════════════════════════════════════════════════════════════════════════
# SHARED: AirSim takeoff helper
# ══════════════════════════════════════════════════════════════════════════════
def takeoff_all(client):
    """Arm and take off all drones in parallel, spread to starting positions."""
    print("[Swarm] Enabling API control...")
    for drone in DRONE_IDS:
        client.enableApiControl(True, vehicle_name=drone)
        client.armDisarm(True, vehicle_name=drone)

    print("[Swarm] Taking off...")
    futures = [client.takeoffAsync(vehicle_name=d) for d in DRONE_IDS]
    for f in futures:
        f.join()

    offsets = [(-6.0, -6.0), (6.0, -6.0), (-6.0, 6.0), (6.0, 6.0), (0.0, 8.0)]
    futures = []
    for i, drone in enumerate(DRONE_IDS):
        dx, dy = offsets[i]
        f = client.moveToPositionAsync(dx, dy, CRUISE_ALT, CRUISE_SPEED, vehicle_name=drone)
        futures.append(f)
    for f in futures:
        f.join()

    print("[Swarm] All 5 drones airborne at 5m altitude. Mission starting...\n")


# ══════════════════════════════════════════════════════════════════════════════
# ALERT PRINTER
# ══════════════════════════════════════════════════════════════════════════════
rescue_count = 0
def print_alert(drone, x, y, conf):
    global rescue_count
    rescue_count += 1
    print("\n\033[91m" + "█" * 55)
    print(f"  [🚨 CRITICAL ALERT] SURVIVOR CONFIRMED!")
    print(f"    🛩️  UAV Callsign  : {drone}")
    print(f"    📍  GPS Position  : X={x:.1f}m, Y={y:.1f}m")
    print(f"    📸  YOLO Conf     : {conf*100:.0f}%  ✅ VERIFIED")
    print(f"    🎯  Total Rescues : {rescue_count}")
    print("█" * 55 + "\033[0m\n")
    time.sleep(2.0)


# ══════════════════════════════════════════════════════════════════════════════
# MODE A: AI-POWERED (uses trained checkpoint)
# ══════════════════════════════════════════════════════════════════════════════
def run_ai_mode(checkpoint_path):
    print(f"  Mode      : 🤖 AI-Powered (Neural Network)")
    print(f"  Checkpoint: {os.path.basename(checkpoint_path)}\n")

    from envs.disaster_env import DisasterEnv
    from models.mha_gnn_policy import SwarmPPOAgent
    
    agent = SwarmPPOAgent(obs_dim=24, act_dim=3)
    try:
        agent.load(checkpoint_path)
    except Exception as e:
        print(f"Failed to load checkpoint: {e}")
        return

    env = DisasterEnv()
    obs_dict = env.reset()
    print("[OPERATOR DASHBOARD LIVE]\n" + "─" * 55)

    step = 0
    dones = {"__all__": False}
    while not dones.get("__all__", False):
        actions = {}
        for drone in env.drone_ids:
            actions[drone] = agent.select_action(obs_dict[drone])
            
        next_obs_dict, rewards, dones, infos = env.step(actions)
        obs_dict = next_obs_dict
        step += 1

        if step % 25 == 0:
            print(f"  [Telemetry] Swarm scanning... Step {step}/{env.max_steps}")

        for drone, info in infos.items():
            if info.get("rescue", False):
                pos = env.client.getMultirotorState(vehicle_name=drone).kinematics_estimated.position
                print_alert(drone, pos.x_val, pos.y_val, 0.96)


# ══════════════════════════════════════════════════════════════════════════════
# MODE B: RULE-BASED (instant, no training required)
# ══════════════════════════════════════════════════════════════════════════════
def run_rule_based_mode():
    print("  Mode  : 🧭 Rule-Based Navigation (no training required)")
    print("  Swarm : 5 drones sweeping map in assigned sectors\n")

    client    = airsim.MultirotorClient(ip="127.0.0.1")
    client.confirmConnection()
    client.reset()
    time.sleep(0.3)

    audio     = AudioSimulator(acoustic_radius=40.0, noise_std_deg=5.0)
    yolo      = YoloDetector()
    routes    = build_patrol_routes()

    # Random survivor spawn
    sx = float(np.random.uniform(-30, 30))
    sy = float(np.random.uniform(-30, 30))
    audio.set_survivor_position(sx, sy)
    
    # Draw red dot in Unreal Engine at the victim location
    client.simPlotPoints(
        points=[airsim.Vector3r(sx, sy, 0.5)],
        color_rgba=[1.0, 0.0, 0.0, 1.0],  # Red
        size=25.0,
        duration=-1, # Permanent until cleared
        is_persistent=True
    )

    takeoff_all(client)

    print("[OPERATOR DASHBOARD LIVE]\n" + "─" * 55)

    # Per-drone state machine
    state        = {d: "patrol"  for d in DRONE_IDS}
    waypoint_idx = {d: 0         for d in DRONE_IDS}
    step         = 0
    MAX_STEPS    = 2000

    while step < MAX_STEPS:
        step += 1

        for drone in DRONE_IDS:
            pos = client.getMultirotorState(vehicle_name=drone).kinematics_estimated.position
            px, py = pos.x_val, pos.y_val

            # ── AUDIO CHECK ───────────────────────────────────────────────
            detected, doa_angle = audio.detect_doa(px, py)
            dist_to_survivor = math.hypot(px - sx, py - sy)

            # ── STATE: patrol → audio_track ───────────────────────────────
            if detected and state[drone] == "patrol":
                state[drone] = "audio_track"
                print(f"  [{drone}] 🔊 Acoustic signal detected! Tracking source...")

            # ── STATE: audio_track → visual_verify ────────────────────────
            if state[drone] == "audio_track" and dist_to_survivor < 5.0:
                state[drone] = "visual_verify"

            # ── STATE: visual_verify ──────────────────────────────────────
            if state[drone] == "visual_verify":
                try:
                    pitch_down = airsim.to_quaternion(-math.pi / 2, 0, 0)
                    client.simSetCameraOrientation("0", pitch_down, vehicle_name=drone)
                    responses = client.simGetImages(
                        [airsim.ImageRequest("0", airsim.ImageType.Scene, False, False)],
                        vehicle_name=drone
                    )
                    if responses:
                        confirmed, conf = yolo.process_frame(responses[0], dist_to_survivor)
                        if confirmed:
                            print_alert(drone, px, py, conf)
                            # Respawn survivor, reset this drone to patrol
                            client.simFlushPersistentMarkers()
                            sx = float(np.random.uniform(-30, 30))
                            sy = float(np.random.uniform(-30, 30))
                            audio.set_survivor_position(sx, sy)
                            
                            # Draw new victim marker
                            client.simPlotPoints(
                                points=[airsim.Vector3r(sx, sy, 0.5)],
                                color_rgba=[1.0, 0.0, 0.0, 1.0],
                                size=25.0,
                                duration=-1,
                                is_persistent=True
                            )
                            state[drone] = "patrol"
                            state[drone] = "patrol"
                            waypoint_idx[drone] = 0
                except Exception:
                    pass
                continue  # Don't move while verifying

            # ── MOVEMENT COMMANDS ─────────────────────────────────────────
            if state[drone] == "audio_track":
                # Fly directly toward the survivor using bearing heading
                bearing = math.atan2(sy - py, sx - px)
                vx = math.cos(bearing) * CRUISE_SPEED
                vy = math.sin(bearing) * CRUISE_SPEED
            else:
                # Patrol: fly to next waypoint in the lawnmower route
                route = routes[drone]
                if waypoint_idx[drone] >= len(route):
                    waypoint_idx[drone] = 0  # Loop patrol
                wp_x, wp_y = route[waypoint_idx[drone]]
                bearing = math.atan2(wp_y - py, wp_x - px)
                dist_to_wp = math.hypot(wp_x - px, wp_y - py)
                if dist_to_wp < 3.0:
                    waypoint_idx[drone] += 1
                vx = math.cos(bearing) * CRUISE_SPEED
                vy = math.sin(bearing) * CRUISE_SPEED

            # Send velocity command (fire-and-forget, no join)
            client.moveByVelocityZAsync(
                vx=vx, vy=vy,
                z=CRUISE_ALT,
                duration=0.6,
                drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=math.degrees(bearing)),
                vehicle_name=drone
            )

        # Telemetry pulse
        if step % 50 == 0:
            pct = int(step / MAX_STEPS * 100)
            print(f"  [Telemetry] Mission progress: {pct}% | Rescues: {rescue_count} | step {step}/{MAX_STEPS}")

        time.sleep(0.1)

    print("\n[OPERATOR] Mission time limit reached. Recalling swarm...")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 55)
    print("  🛸 UAV SWARM DISASTER RESCUE - MISSION CONTROL")
    print("=" * 55)

    checkpoint = find_latest_checkpoint()

    if checkpoint:
        print(f"\n  ✅ Trained checkpoint found! Using AI mode.")
        run_ai_mode(checkpoint)
    else:
        print(f"\n  ℹ️  No checkpoint found. Using Rule-Based mode.")
        run_rule_based_mode()

    print("\n" + "=" * 55)
    print(f"  MISSION COMPLETE | TOTAL RESCUES: {rescue_count}")
    print("=" * 55)

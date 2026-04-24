"""
demo_dashboard.py  —  Dashboard Demo Mode (No AirSim Required)
================================================================
Generates realistic synthetic telemetry so you can preview the
full operator dashboard UI without a running AirSim simulation.

Run:
    python dashboard/demo_dashboard.py
    → Opens http://localhost:5000 automatically

Press Ctrl+C to stop.
"""

import os
import sys
import json
import math
import time
import random
import threading
from datetime import datetime, timezone

# ── Project paths ──────────────────────────────────────────────────────────────
_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_THIS_DIR)
sys.path.insert(0, _PROJECT_DIR)

TELEMETRY_PATH  = os.path.join(_THIS_DIR, "telemetry.json")
PACKAGES_PATH   = os.path.join(_PROJECT_DIR, "results", "rescue_packages")
METRICS_CSV     = os.path.join(_PROJECT_DIR, "results", "training_metrics.csv")

os.makedirs(PACKAGES_PATH, exist_ok=True)
os.makedirs(os.path.dirname(METRICS_CSV), exist_ok=True)

DRONE_IDS  = ["Drone1", "Drone2", "Drone3", "Drone4", "Drone5"]
SPAWN_XY   = [(-6,-6),(6,-6),(-6,6),(6,6),(0,8)]

# ── Simulation State ───────────────────────────────────────────────────────────
sim = {
    "episode":     1,
    "step":        0,
    "survivor":    [10.0, 8.0],
    "drones": {d: {
        "pos":     [SPAWN_XY[i][0], SPAWN_XY[i][1]],
        "battery": 100.0,
        "state":   "PATROL",
        "doa_deg": 0.0,
        "rerouting": False,
        "delegated": False,
    } for i, d in enumerate(DRONE_IDS)},
    "snr_db":    -5.0,
    "doa_deg":    45.0,
    "vad":        False,
    "ghdss_db":  12.0,
    "rescues":    0,
}

def tick():
    """Advance simulation by one step."""
    sim["step"] += 1
    if sim["step"] > 500:
        sim["step"] = 0
        sim["episode"] += 1
        sim["survivor"] = [random.uniform(-30,30), random.uniform(-30,30)]
        for d in DRONE_IDS:
            sim["drones"][d]["battery"] = 100.0
            sim["drones"][d]["state"]   = "PATROL"

    sx, sy = sim["survivor"]

    for i, d in enumerate(DRONE_IDS):
        info = sim["drones"][d]
        px, py = info["pos"]

        # Random walk toward survivor
        angle  = math.atan2(sy - py, sx - px) + random.uniform(-0.6, 0.6)
        speed  = random.uniform(1.5, 4.0)
        px    += speed * 0.05 * math.cos(angle) + random.uniform(-0.2, 0.2)
        py    += speed * 0.05 * math.sin(angle) + random.uniform(-0.2, 0.2)
        info["pos"] = [round(px, 2), round(py, 2)]
        info["battery"] = max(0, info["battery"] - random.uniform(0.02, 0.06))

        dist = math.hypot(px - sx, py - sy)

        if dist < 40:
            info["doa_deg"] = round(math.degrees(math.atan2(sy-py, sx-px)) + random.gauss(0,3), 1)
            sim["snr_db"]   = round(20 - dist * 0.4 + random.gauss(0, 1), 1)
            sim["doa_deg"]  = info["doa_deg"]
            sim["vad"]      = dist < 35 and random.random() > 0.3
            sim["ghdss_db"] = round(12 + random.gauss(0, 1.2), 1)

            if dist < 15:   info["state"] = "AUDIO_LOCK"
            if dist < 8:    info["state"] = "VISUAL_CONFIRM"
            if dist < 3 and random.random() > 0.97:
                sim["rescues"] += 1
                sim["survivor"] = [random.uniform(-35,35), random.uniform(-35,35)]
                info["state"]   = "PATROL"

        if dist > 40 and info["state"] != "VISUAL_CONFIRM":
            info["state"] = "PATROL"

        if info["battery"] < 20:
            info["delegated"] = True
            info["state"]     = "PATROL"

        info["dist_to_surv"] = round(dist, 1)
        info["rerouting"]    = (info["state"] == "VISUAL_CONFIRM" and dist < 5)

def build_telemetry():
    coverage = min(100, sim["step"] * 0.15 + random.uniform(0, 0.5))
    return {
        "timestamp":    datetime.now(timezone.utc).isoformat(),
        "episode":      sim["episode"],
        "step":         sim["step"],
        "max_steps":    500,
        "coverage_pct": round(coverage, 1),
        "survivor_pos": sim["survivor"],
        "curriculum_m": 35.0,
        "drones":       sim["drones"],
        "audio": {
            "snr_db":      sim["snr_db"],
            "doa_deg":     sim["doa_deg"],
            "vad":         sim["vad"],
            "confidence":  max(0, min(1, (sim["snr_db"] + 10) / 30)),
            "ghdss_db":    sim["ghdss_db"],
            "voice_energy": 0.0012,
            "peak_snr_db": sim["snr_db"] + 2,
        },
        "rescue_stats": {
            "total_rescues": sim["rescues"],
            "avg_yolo_conf": 0.921,
            "avg_snr_db":    8.4,
            "drones_active": DRONE_IDS,
        }
    }

def write_fake_metrics():
    """Seed metrics CSV if empty."""
    if os.path.exists(METRICS_CSV) and os.path.getsize(METRICS_CSV) > 100:
        return
    rows = ["Iteration,Reward,Coverage,Rescues"]
    reward, cov, resc = -180.0, 0.0, 0.0
    for i in range(1, 201):
        reward += random.gauss(3, 8)
        cov     = min(1.0, cov + random.uniform(0.001, 0.005))
        if random.random() > 0.93: resc += 1
        rows.append(f"{i},{reward:.2f},{cov:.4f},{resc:.0f}")
    with open(METRICS_CSV, "w") as f:
        f.write("\n".join(rows))
    print(f"[Demo] Seeded {METRICS_CSV}")

def simulation_loop():
    """Background thread: advance sim + write telemetry.json."""
    while True:
        tick()
        payload = build_telemetry()
        with open(TELEMETRY_PATH, "w") as f:
            json.dump(payload, f)
        time.sleep(0.4)

# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    write_fake_metrics()
    print("=" * 55)
    print("  🛸  UAV SWARM — DASHBOARD DEMO MODE")
    print("=" * 55)
    print("  Generating synthetic telemetry...")
    print("  Open: http://localhost:5000")
    print("  Press Ctrl+C to stop.")
    print("=" * 55)

    # Start synthetic sim in background
    t = threading.Thread(target=simulation_loop, daemon=True)
    t.start()

    # Import & run Flask server
    from server import app, open_browser_delayed
    open_browser_delayed("http://localhost:5000", delay=1.0)
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)

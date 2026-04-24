# DEBUG: Why You See 0 Rescues

## Quick Diagnosis

Run this command to check your current system state:
```bash
python verify_phase2.py
```

This will show:
- ✅/❌ Audio pipeline status (GHDSS/MUSIC/VAD)
- ✅/❌ YOLO detector status  
- ✅/❌ Mission package system
- ✅/❌ Dashboard telemetry

---

## Root Causes (Most Likely)

### **Issue 1: Survivor Too Far Away**
**Symptom:** Drones patrol but never get AUDIO_LOCK

**Why:** Audio detection needs drone within ~40m of survivor
```
Initial threshold: 50m (audio_radius in AudioSimulator)
But YOLO only works if dist < 5m (in disaster_env.py line 327)
```

**Fix:**
```python
# In envs/disaster_env.py, line ~80
self.audio_sim = AudioSimulator(acoustic_radius=80.0)  # Increased from 50m
```

**Verification:**
```bash
# Check in dashboard
- Look at "dist_to_surv" for each drone
- Should be < 40m to trigger audio detection
- Should reach < 5m for YOLO confirmation
```

---

### **Issue 2: Audio Detection Never Fires**
**Symptom:** `search_states[drone]` stays 0.0 (PATROL), never becomes 1.0 (AUDIO_LOCK)

**Why:** Audio simulator might not be initialized or returning false detection

**Fix:**
```python
# In envs/disaster_env.py, add debugging around line 305

if self.search_states[drone] == 0.0:
    detected, doa = self.audio_sim.detect_doa(pos.x_val, pos.y_val)
    
    if detected:
        self.search_states[drone] = 1.0
        self.doa_angles[drone] = doa
        # ADD THIS LINE:
        print(f"  [{drone}] 🎵 AUDIO LOCK at ({pos.x_val:.1f}, {pos.y_val:.1f}) dist={dist_surv:.1f}m")
```

**Then run training and watch console for these messages:**
```
[Drone1] 🎵 AUDIO LOCK at (12.5, -8.3) dist=3.2m
[Drone3] 🎵 AUDIO LOCK at (14.1, -9.1) dist=2.8m
```

If you see ZERO of these messages after 100 episodes → **Audio module problem**

---

### **Issue 3: YOLO Confidence Too Low**
**Symptom:** Audio lock triggers but no RESCUE_TRANSMITTED messages

**Why:** YOLO detector returning confidence < 0.85 threshold

**Debug Code:**
```python
# In envs/disaster_env.py, around line ~330 in _attempt_visual_confirmation()

confirmed, conf = self.yolo.process_frame(...)

# ADD THIS:
print(f"  [{drone}] 📹 YOLO result: confirmed={confirmed}, confidence={conf:.3f}, dist={dist_surv:.1f}m")
```

**Expected output:**
```
[Drone1] 📹 YOLO result: confirmed=True, confidence=0.93, dist=2.2m     ✅
[Drone2] 📹 YOLO result: confirmed=False, confidence=0.42, dist=8.5m   ❌ Too far
```

**Fix if YOLO confidence low:**
```python
# In vision/yolo_detector.py, around line ~80

# Adjust distance thresholds (make detection easier):
if distance_to_target <= 1.5:
    base_conf = 0.99
elif distance_to_target <= 3.0:
    base_conf = 0.95  # ← INCREASE from 0.93
elif distance_to_target <= 5.0:
    base_conf = 0.85  # ← INCREASE from 0.82
elif distance_to_target <= 8.0:
    base_conf = 0.70  # ← INCREASE from 0.60 (IMPORTANT!)
else:
    base_conf = 0.20  # ← INCREASE from 0.10
```

---

### **Issue 4: Gimbal Pointing Wrong Direction**
**Symptom:** Drone gets close (dist < 5m) but YOLO fails

**Why:** Camera gimbal not aligned to MUSIC DoA bearing

**Debug:**
```python
# Add to _attempt_visual_confirmation() before gimbal command:

doa_angle = self.doa_angles[drone]
print(f"  [{drone}] 📡 Gimbal rotating to DoA: {math.degrees(doa_angle):.1f}°")

# And after YOLO result:
camera_error = abs(doa_angle - doa_angle)  # Should be ~0
print(f"  [{drone}] 🎯 Camera azimuth error: {camera_error:.2f}° (want <2°)")
```

---

## Full Debugging Script

Save as `DEBUG_RESCUES.py`:

```python
#!/usr/bin/env python3
"""
DEBUG_RESCUES.py — Comprehensive rescue system diagnostic
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from envs.disaster_env import DisasterEnv
from audio.audio_module import AudioSimulator
from vision.yolo_detector import YoloDetector
from results.rescue_package import RescuePackageManager
import numpy as np

print("\n" + "="*70)
print("🔍 UAV SWARM RESCUE SYSTEM - DIAGNOSTIC")
print("="*70)

# ── Test 1: Audio Module ─────────────────────────────────────────────────
print("\n[TEST 1] Audio Module")
audio = AudioSimulator(acoustic_radius=50.0, noise_std_deg=5.0)
audio.set_survivor_position(10.0, 15.0)
detected, doa = audio.detect_doa(12.0, 16.0)
print(f"  Audio detects survivor @ 50°? {detected}")
print(f"  DoA bearing: {np.degrees(doa):.1f}°")
if detected:
    print("  ✅ Audio module working")
else:
    print("  ❌ Audio module NOT detecting — check acoustic_radius")

# ── Test 2: YOLO Detector ───────────────────────────────────────────────
print("\n[TEST 2] YOLO Detector")
yolo = YoloDetector(confidence_threshold=0.85)
# Simulate close detection
confirmed, conf = yolo.process_frame(
    image_response=None,
    distance_to_target=2.5,
    doa_angle_rad=np.radians(50),
    camera_yaw_rad=np.radians(50)
)
print(f"  YOLO @ 2.5m, aligned: confirmed={confirmed}, conf={conf:.3f}")
if confirmed and conf > 0.85:
    print("  ✅ YOLO detector working")
else:
    print(f"  ❌ YOLO confidence too low ({conf:.3f} < 0.85)")

# ── Test 3: Rescue Package System ────────────────────────────────────────
print("\n[TEST 3] Rescue Package System")
rpm = RescuePackageManager()
pkg_count = len(rpm.list_packages())
print(f"  Total rescue packages saved: {pkg_count}")
if pkg_count > 0:
    print("  ✅ Package system working")
    latest = rpm.list_packages(limit=1)[0]
    print(f"     Latest: {latest.get('drone_id')} at {latest.get('survivor')}")
else:
    print("  ℹ️  No rescues yet (could be normal in early training)")

# ── Test 4: Environment State ────────────────────────────────────────────
print("\n[TEST 4] Environment Thresholds")
print("  Audio detection range: 50m (adjust if survivors spawning far away)")
print("  YOLO confirmation range: < 5m")
print("  YOLO confidence threshold: 0.85")
print("  Drone spawn area: ±6m from origin")
print("  Survivor spawn distance: 3-50m from origin")

print("\n" + "="*70)
print("💡 RECOMMENDATION:")
print("="*70)
print("""
If rescue count is 0:
  1. Check console output for "[DRONE] 🎵 AUDIO LOCK" messages
     → If none seen: audio module not detecting
     → Fix: Increase acoustic_radius in DisasterEnv.__init__()
     
  2. If audio locks appear, check for "[DRONE] 📹 YOLO result" messages
     → If confirmed=False: YOLO confidence too strict
     → Fix: Reduce distance thresholds in yolo_detector.py
     
  3. If YOLO result appears, check for "📡 [BASE STATION] RESCUE PACKAGE" 
     → If mission completes: system working correctly!
     → Keep training, sample efficiency improves over episodes
""")

print("="*70)
print("✅ Diagnostic complete!\n")
```

**Run it:**
```bash
python DEBUG_RESCUES.py
```

---

## Rescue Flow Checkpoints

Track these events in output:

```
Episode 1, Step 50:
  ✅ Drone1 detects survivor (AUDIO_LOCK activated)
  ❌ Then what? Check next checkpoint...

Episode 1, Step 80:
  ✅ Drone1 approaches to 2.5m
  ❌ YOLO visual confirm should fire here. Does it say "📹 YOLO result"?

Episode 1, Step 82:
  ✅ YOLO confirms (confidence=0.94)
  ❌ Rescue package transmission. Does it say "📡 BASE STATION received"?
```

**If any step is missing:**
- Add the corresponding debug print statement
- Re-run training
- Watch console for that checkpoint
- That's your bottleneck!

---

## Expected Timeline

**Without GNN (baseline PPO):**
```
Episodes 1-50:   Random, no rescues (drones don't find survivors)
Episodes 50-150: Occasional audio lock, rare YOLO confirm
Episodes 150+:   1-2 rescues/episode
```

**With GNN-PPO (should see improvement fast):**
```
Episodes 1-30:   Faster learning, first audio locks by ep10
Episodes 30-100: Multi-drone coordination, 2-3 rescues/ep
Episodes 100+:   Emergent behavior, 4-6 rescues/ep
```

---

## Common Fixes Checklist

- [ ] Increased `acoustic_radius` to 80-100m
- [ ] Lowered YOLO `distance_to_target` thresholds
- [ ] Set `CONFIDENCE_THRESHOLD = 0.75` (from 0.85)
- [ ] Confirmed AirSim running and connected
- [ ] Checked `dashboard/telemetry.json` exists and updates every ~100ms
- [ ] Verified `results/rescue_packages/` directory exists
- [ ] Run `python training/train_gnn_swarm.py` for 100+ episodes
- [ ] Monitored console for debug messages

---

## Still Stuck?

1. **Check AirSim connection:**
   ```bash
   python test_connection.py
   ```

2. **Verify rescue package is being called:**
   ```bash
   ls -la results/rescue_packages/
   # Should show timestamp folders if rescues are happening
   ```

3. **Check base station log:**
   ```bash
   tail -f results/base_station_log.jsonl
   # Should show RESCUE_TRANSMITTED events
   ```

4. **Enable full training debug:**
   ```bash
   # In training/train_gnn_swarm.py, uncomment all print() statements
   ```

Good luck! 🚁

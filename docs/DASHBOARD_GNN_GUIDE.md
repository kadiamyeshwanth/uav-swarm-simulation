# 🚁 GNN Dashboard & Rescue Debugging Complete Guide

## Quick Start (3 Steps)

### Step 1: Enable GNN Dashboard
Add this line to your HTML template (replace main.js with main-gnn.js):

**In `dashboard/templates/index.html`, find this line (around line 450):**
```html
<script src="static/main.js"></script>
```

**Replace with:**
```html
<script src="static/main-gnn.js"></script>
```

Then restart the dashboard:
```bash
python dashboard/server.py
# Open http://localhost:5000
```

### Step 2: Check for GNN Visualization
When running training, look for:
- **Cyan dashed lines** on the map = GNN communication edges
- **Yellow circles** around drones = Audio detection range  
- **Mission Log entries** for audio locks and drones rerouting

### Step 3: Debug Rescue Count
If rescues = 0:
```bash
python DEBUG_RESCUES.py
# This shows exactly where the pipeline is failing
```

---

## Dashboard Components Explained

### 🗺️ Swarm Map (Center Top)

**Visual Elements:**

| Symbol | Meaning |
|--------|---------|
| `◯` (cyan) | Drone in PATROL mode (searching) |
| `◈` (yellow) | Drone in AUDIO_LOCK (tracking target) |
| `★` (red) | Drone in VISUAL_CONFIRM (confirming rescue) |
| `⬤` (green) | Home position (0,0) |
| `⊕` (red) | Survivor/victim location |
| `- - -` (cyan) | GNN communication link (signal strength) |
| `○` (faint yellow) | Audio detection radius (50m) |

**What is each element?**

1. **Drone States** - Color indicates what each drone is doing
   - PATROL (blue): Searching for audio signal
   - AUDIO_LOCK (yellow): Detected audio, tracking direction
   - VISUAL_CONFIRM (red): Attempting YOLO confirmation

2. **GNN Edges** - Represent graph neural network connections
   - Drawn between drones within 300m range
   - Thicker/brighter = stronger signal (closer together)
   - These edges carry information during training

3. **Battery Percentage** - Each drone shows battery level
   - Green (>40%) = Healthy
   - Orange (20-40%) = Warning
   - Red (<20%) = Critical (drone will hover)

**Example Healthy Rescue Flow:**

```
Step 1:  Drone1 in PATROL at (25m, 18m)
         └─ Searching search pattern

Step 2:  Drone1 approaches survivor at (2m away)
         └─ AUDIO_LOCK triggered (turns yellow ◈)
         └─ GNN edges activate to nearby drones

Step 3:  Drone1 within 5m AND audio-locked
         └─ VISUAL_CONFIRM starts (turns red ★)
         └─ YOLO confidence building

Step 4:  YOLO confidence > 0.85
         └─ RESCUE confirmed! ✅
         └─ New survivor spawns
         └─ Drone2 and Drone3 reroute to help
```

---

### 📊 Left Panel (Drone Cards)

Each card shows real-time status:

```
┌─────────────────────────┐
│ Drone1          PATROL  │  ← State badge (color-coded)
│                         │
│ Pos: (12.5, -8.3)       │  ← Current world position
│ Distance: 3.2m          │  ← To survivor
│                         │
│ Battery: 87.3%          │  ← With colored bar
│ ▓▓▓▓▓▓▓░░░              │
└─────────────────────────┘
```

**Color Indicators:**

| Color | Meaning |
|-------|---------|
| 🔵 Cyan | Normal patrol |
| 🟡 Yellow | Audio lock active |
| 🔴 Red | Visual confirmation attempt |
| ⚪ Gray | Low battery → hovering |

---

### 🎙️ Audio Pipeline (Left Panel)

Shows the 4-stage audio processing:

```
🔇 GHDSS Noise Suppression: 5.2 dB
   [████░░░░░] 40 dB SNR

📡 MUSIC DoA Estimation: 47.3°
   SNR: 18.5 dB
   [compass diagram]

◎ VAD Detection: ACTIVE
   Confidence: 0.947
```

**What Each Stage Does:**

1. **GHDSS** - Removes microphone noise
   - Higher dB = better noise suppression
   - Need > 0 dB to detect audio

2. **MUSIC** - Estimates direction to sound (bearing)
   - Shows angle in degrees (0-360°)
   - SNR = signal-to-noise ratio in dB
   - Need SNR > 5 dB for reliable detection

3. **VAD** - Detects if someone is speaking
   - Confidence 0-1 (higher = more confident)
   - Need > 0.5 for detection

**Bad Signs:**

- ❌ GHDSS shows "0 dB gain" → Microphone config issue
- ❌ MUSIC shows "0°" → Sound not detected
- ❌ VAD shows "INACTIVE" despite close position → Too quiet/far

---

### 📋 Mission Log (Right Panel)

**Example Healthy Log:**

```
11:43:22 · Drone1  🎵
  Audio lock acquired - tracking target
  [locks_active: 1]

11:43:23 · Drone1  🎯
  Approaching survivor (2.1m)
  
11:43:24 · Drone1  ✅ RESCUE CONFIRMED!
  YOLO Confidence: 0.934
  [SNR: 12.5dB] [Coords: 12.1, -8.3]

11:43:25 · Drone2  🔄 Rerouting
  Assisting with rescue

11:43:30 · Drone3  🎵 Audio lock
  New survivor detected
  [locks_active: 1]
```

**Log Entry Colors:**

- 🎵 Yellow = Audio event
- 🎯 Orange = Approaching target  
- ✅ Green = Rescue confirmed
- 🔄 Cyan = Drone rerouting
- ⚠️ Red = Error/warning

---

## Rescue Pipeline Debugging

### The 5-Stage Rescue Process

```
┌─────────────────────────────────────────────────────────┐
│                   DISASTER RESCUE PIPELINE              │
│                                                         │
│  Stage 1: Audio Detection (AUDIO_LOCK)                 │
│  ├─ Audio detected? YES / NO                           │
│  └─ Distance to survivor: ?m (need <40m)               │
│                      ↓                                  │
│  Stage 2: Drone Approach                               │
│  ├─ Drone moving toward sound? YES / NO                │
│  └─ Distance to survivor: ?m (need <5m)                │
│                      ↓                                  │
│  Stage 3: Visual Confirmation (YOLO)                   │
│  ├─ Gimbal rotates to MUSIC bearing?                   │
│  └─ YOLO confidence: ?% (need >85%)                    │
│                      ↓                                  │
│  Stage 4: Mission Complete                             │
│  ├─ Rescue package saved ✅                            │
│  ├─ Evidence image collected ✅                        │
│  └─ Base station notified ✅                           │
│                      ↓                                  │
│  Stage 5: Swarm Coordination                           │
│  ├─ 2 nearest drones reroute ✅                        │
│  └─ New survivor spawned ✅                            │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

### Debug Each Stage

**Stage 1: Audio Lock Not Triggering**

```bash
# What to look for in console:
# EXPECTED: [Drone1] 🎵 AUDIO_LOCK at (12.5, -8.3) | dist_surv=3.2m DoA=47.1°
# ❌ NOT APPEARING? Audio pipeline problem

# Fix 1: Check acoustic radius
# In envs/disaster_env.py, line ~80:
self.audio_sim = AudioSimulator(acoustic_radius=80.0)  # Increase from 50

# Fix 2: Check survivor spawn distance  
# Early episodes should spawn closer
print(f"Survivor at: {sx:.1f}, {sy:.1f}")  # Add this debug line
```

**Stage 2: Drone Not Approaching**

```bash
# EXPECTED: Drone position gradually gets closer to survivor
# PROBLEM: Distance stays far (>10m) despite audio lock

# This means PPO policy not trained to approach
# Solution: Train more episodes (this is normal early on)
# Or reduce curriculum distance to make task easier
```

**Stage 3: YOLO Confirmation Failing**

```bash
# EXPECTED: [Drone1] 📹 YOLO result: confirmed=True, confidence=0.93, dist=2.2m
# ❌ GETTING: confirmed=False, confidence=0.42, dist=8.5m

# Problem: Confidence too low
# Fix: Adjust YOLO thresholds in vision/yolo_detector.py

# Current thresholds:
if distance_to_target <= 1.5:
    base_conf = 0.99
elif distance_to_target <= 3.0:
    base_conf = 0.93
elif distance_to_target <= 5.0:
    base_conf = 0.82  # ← REDUCE to 0.75 if failing
elif distance_to_target <= 8.0:
    base_conf = 0.60  # ← REDUCE to 0.45 if failing
```

**Stage 4-5: Not Seeing Base Station Messages**

```bash
# EXPECTED: 
# '█' * 55 \n
#   📡 [BASE STATION] RESCUE PACKAGE RECEIVED\n
#   Drone: Drone1\n
#   Location: X=12.1m, Y=-8.3m\n
#   YOLO Conf: 93.4%\n

# ❌ NOT APPEARING? Mission package system issue

# Check:
ls -la results/rescue_packages/
# Should have timestamped folders if rescues happening
# Each folder = one rescue

# Check base station log:
tail -50 results/base_station_log.jsonl
# Should have RESCUE_TRANSMITTED events
```

---

## Common Issues & Solutions

### Issue: "0 rescues after 100 episodes"

**Root Cause Analysis (RCA):**

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| No "🎵 AUDIO_LOCK" messages | Audio not detecting | Increase `acoustic_radius` |
| Audio locks but no YOLO | YOLO threshold too strict | Reduce confidence thresholds |
| YOLO confirms but no rescue saved | Gimbal aim wrong | Check `compute_gimbal_quaternion()` |
| Rescues saved but dashboard shows 0 | Mission log reader broken | Run: `python results/rescue_package.py list` |

**Quick Diagnosis Flow:**

```
Run training for 50 episodes
  ↓
Check console for 🎵 AUDIO_LOCK messages
  → If ZERO: Fix audio module (increase range)
  → If YES: Continue
  ↓
Look for 📹 YOLO result in console
  → If NO: Drone not approaching (PPO problem, keep training)
  → If YES continue
  ↓
Check for ✅ RESCUE CONFIRMED
  → If NO: YOLO confidence too high
  → Fix thresholds in yolo_detector.py
  ↓
Check dashboard:
  lst results/rescue_packages/ | wc -l
  → Should match console rescue count
```

### Issue: "GNN Edges not showing on map"

**Cause:** JavaScript not getting telemetry with GNN data

**Fix:**
```bash
# Check telemetry is being written:
tail dashboard/telemetry.json | grep gnn_debug

# Should show:
#   "gnn_debug": {
#     "audio_locks": ["Drone1"],
#     "potential_edges": [
#       {"from": "Drone1", "to": "Drone2", "distance_m": 18.5, ...}
#     ],
#     ...
#   }
```

### Issue: "Mission log entries not appearing"

**Cause 1:** Using old main.js instead of main-gnn.js
```html
<!-- In index.html -->
<script src="static/main-gnn.js"></script>  ← Should be this
<!-- NOT: <script src="static/main.js"></script> -->
```

**Cause 2:** Console errors in browser
```javascript
// Open browser console (F12) → Console tab
// Look for JavaScript errors
// Check network tab to see if telemetry API is responding:
// GET /api/telemetry → Should return 200
```

---

## Optimization Tips

### If rescues are very slow (0-1 per 1000 episodes):

1. **Reduce acoustic range - make audio easier to trigger:**
   ```python
   # In envs/disaster_env.py, line ~80
   self.audio_sim = AudioSimulator(acoustic_radius=50.0, noise_std_deg=2.0)
   # noise_std_deg=2.0 makes bearing more reliable
   ```

2. **Loosen YOLO confidence - easier visual confirmation:**
   ```python
   # In vision/yolo_detector.py, change threshold:
   CONFIDENCE_THRESHOLD = 0.75  # Down from 0.85
   ```

3. **Spawn survivors closer early on:**
   ```python
   # In envs/disaster_env.py reset() method:
   if self.current_episode < 150:
       dist = np.random.uniform(3.0, 8.0)  # Closer range
   ```

4. **Use GNN to help coordination:**
   ```bash
   # Instead of PPO-only, use GNN-PPO:
   python training/train_gnn_swarm.py
   # Should see 4-6 rescues/episode once trained
   ```

---

## Expected Benchmarks

### Baseline PPO (no GNN):
```
Episodes 1-100:    0 rescues (random exploration)
Episodes 100-300:  0-1 rescues (slow learning)
Episodes 500+:     1-2 rescues (mature policy)
Best case:         3 rescues/episode
```

### With GNN-PPO:
```
Episodes 1-50:     0 rescues (GNN still untrained)
Episodes 50-150:   1-2 rescues (emergent coordination)
Episodes 200+:     4-6 rescues (learned swarm behavior)
Best case:         8-10 rescues/episode (theoretical max)
```

---

## Advanced: Interpreting GNN Edges

When you see GNN edges on the map:

```
Drone1 ~~~ Drone2  (cyan dashed line)
Drone1 === Drone3  (cyan solid line, thick)
```

**Interpretation:**

- **Thick/bright edge** = Drones very close, strong signal
  - Ideal for passing GNN messages
  - Both drones can help each other

- **Thin/faint edge** = Drones far apart, weak signal  
  - GNN still processes but with lower confidence
  - Gradual loss of coordination

- **No edge** = Drones beyond 300m range
  - Cannot directly communicate
  - Information must propagate through intermediate drones

**Example Healthy Configuration:**

```
      Drone1 (AUDIO_LOCK) ~~~ Drone2 (PATROL)
           \  ═══════════════ /
              \             /
               + Drone3 +
              (PATROL - close centrally)

Interpretation:
- Drone1 detected audio, locked on target
- Drones 2&3 nearby, getting updated via GNN edges
- When Drone1 confirms rescue, 2&3 automatically reroute
```

---

## Monitoring During Training

```bash
# Terminal 1: Run training
python training/train_gnn_swarm.py

# Terminal 2: Monitor rescues in real-time
watch -n 1 "ls results/rescue_packages/ | wc -l"

# Terminal 3: Stream logs
tail -f *.txt | grep -E "AUDIO_LOCK|RESCUE|YOLO"

# Browser: Open dashboard
open http://localhost:5000
# Watch the map for GNN edges appearing/disappearing
```

---

## Questions?

**Q: Why are drones making random squares?**
A: Early training - the PPO policy is exploring. After 100 episodes should see more directed movement.

**Q: Why is battery always 100% at episode start?**
A: Drones reset on each episode. If battery drains too fast, reduce `effort` scaling in `step()`.

**Q: Why do all drones go to the same spot?**
A: Without good GNN coordination, they act independently. RNN should learn diversity after training.

**Q: Can I run multiple episodes in parallel?**
A: Not currently - AirSim is single-instance. But you can run multiple learning runs with different random seeds.

---

Good luck with your swarm! Monitor the map and logs carefully. 🚁✨

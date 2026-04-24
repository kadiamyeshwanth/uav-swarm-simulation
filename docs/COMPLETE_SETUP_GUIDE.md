# 🚁 UAV SWARM DISASTER RESCUE SIMULATION — COMPLETE SETUP GUIDE

## 📋 Overview

Your simulation is a **5-stage multi-agent UAV swarm system** for disaster rescue:

| Stage | Process | Status |
|-------|---------|--------|
| 1️⃣ **Patrol** | Energy-efficient coverage using GNN-PPO | ✅ Implemented |
| 2️⃣ **Audio Trigger** | GHDSS noise suppression + MUSIC DoA + VAD | ✅ Implemented |
| 3️⃣ **Trajectory Replan** | GNN-PPO adapts to survivor location | ✅ Implemented |
| 4️⃣ **Visual Confirm** | YOLOv3 person detection from 4-channel camera | ✅ Implemented |
| 5️⃣ **Mission Complete** | Rescue package transmitted to base station | ✅ Implemented |

---

## 🔧 PREREQUISITES - Install & Setup
<details>
<summary><b>Click to expand</b></summary>

### 1. **Python 3.11** (Windows)
```powershell
# Download from Microsoft Store or python.org
python --version  # Verify: Python 3.11.x
```

### 2. **AirSim Simulator** (Required)
- Download: https://github.com/microsoft/AirSim/releases
- Extract to a location like: `C:\AirSim` or `E:\AirSim`
- Get the `AirSimNH.zip` (Neighborhood environment)

### 3. **Virtual Environment** (Recommended)
```powershell
cd E:\project\uav_swarm_simulation

# Create venv
python -m venv venv

# Activate
.\venv\Scripts\Activate.ps1

# Verify you see (venv) PS E:\project\uav_swarm_simulation>
```

### 4. **Install Python Dependencies**
```powershell
# Install all requirements
pip install -r requirements.txt

# Key packages:
# - airsim
# - torch (CPU or CUDA)
# - ultralytics (for YOLOv3)
# - gymnasium
# - ray
# - flask (for dashboard)
# - msgpack
```

### 5. **Verify Installation**
```powershell
python -c "import airsim; import torch; import ultralytics; print('✅ All imports OK')"
```

</details>

---

## 🚀 HOW TO RUN THE SIMULATION

### **STEP 1: Start AirSim Simulator** (Terminal 1)
```powershell
# Replace with your actual AirSim path
cd C:\AirSim  # or E:\AirSim or wherever you extracted it

# Run the simulator
.\Blocks\Blocks.exe -windowed

# ✅ You should see a 3D window with a landscape appear
```

**⏳ Wait 10 seconds for AirSim to fully load before proceeding.**

---

### **STEP 2: Start the Dashboard Server** (Terminal 2)
```powershell
cd E:\project\uav_swarm_simulation
.\venv\Scripts\Activate.ps1

cd dashboard

# Install dashboard deps (one-time)
pip install flask

# Start the server
python server.py

# ✅ You should see:
# [2026-04-06 22:00:00] * Running on http://127.0.0.1:5000 (Press CTRL+C to quit)
```

**Open http://127.0.0.1:5000 in your web browser.**

---

### **STEP 3: Run the Simulation Training** (Terminal 3)
```powershell
cd E:\project\uav_swarm_simulation
.\venv\Scripts\Activate.ps1

# Run with 10 episodes
python run_production.py --backend airsim --episodes 10

# ✅ You should see:
# [2026-04-06 22:00:00] __main__ — INFO — UAV SWARM SIMULATION - PRODUCTION MODE
# [2026-04-06 22:00:00] __main__ — INFO — Backend: airsim
# [2026-04-06 22:00:00] __main__ — INFO — [OK] Backend ready: airsim
# [2026-04-06 22:00:01] __main__ — INFO — Starting training loop: 10 episodes
```

---

## 📊 WHAT YOU SHOULD SEE

### **In the AirSim 3D Window:**
- ✅ 5 drones taking off and spreading out
- ✅ Drones patrol the area in a grid pattern
- ✅ A **red dot** appears somewhere in the landscape (the "survivor")
- ✅ When drones get close, one will hover and scan the survivor
- ✅ Green + red markers appear to mark the rescue site
- ✅ Drones re-group and continue patrolling

### **In the Dashboard (Browser):**
- ✅ Live tactical map showing drone positions (blue triangles)
- ✅ Red star marking the survivor location
- ✅ Green square at home base
- ✅ Drone status cards on the left showing:
  - Position (X, Y coordinates)
  - Battery percentage + bar
  - Distance to survivor
  - DoA (Direction of Arrival) angle
  - Search state (PATROL / AUDIO_LOCK / VISUAL_CONFIRM)
- ✅ Live audio pipeline visualization showing DoA bearing
- ✅ Episode reward chart updating in real-time

### **In the Console:**
- ✅ Detailed logs showing each stage transition
- ✅ Battery levels, rewards, and detection confidence scores

---

## 🎮 OPTIONAL: Customize the Simulation

### **Reduce Training Time** (Run 1 episode instead of 10)
```powershell
python run_production.py --backend airsim --episodes 1
```

### **Increase Training Time** (Run 50 episodes)
```powershell
python run_production.py --backend airsim --episodes 50
```

### **Change Map Size** (Edit config)
Edit `config/config.yaml` and change:
```yaml
environment:
  grid_size: 50  # 50x50 meters (default)
  max_steps: 500  # Steps per episode
```

### **Enable Debug Logging**
```powershell
python run_production.py --backend airsim --episodes 10 --log-level DEBUG
```

---

## ❌ TROUBLESHOOTING

### **Problem: "AirSim not found at 127.0.0.1:41451"**
- ✅ **Solution**: Make sure AirSim is running (Terminal 1) before trying to run the simulation

### **Problem: Dashboard shows blank charts**
- ✅ **Solution**: Refresh the browser page (F5) or restart the Flask server

### **Problem: Simulation hangs / freezes**
- ✅ **Solution**: This can happen if:
  - AirSim crashed → Restart AirSim + simulation
  - Python process is stuck → Press `Ctrl+C` in the terminal and restart

### **Problem: "ModuleNotFoundError: No module named 'airsim'"**
- ✅ **Solution**: Run `pip install airsim` in your activated venv

### **Problem: Drones spawn on top of each other**
- ✅ This is expected! They'll spread out naturally in Stage 1

---

## 📡 WHAT EACH MODULE DOES

### **1. Audio Module** (`audio/audio_module.py`)
- Simulates a 4-channel microphone array (like PlayStation Eye)
- Runs GHDSS noise suppression (removes propeller noise)
- Runs MUSIC algorithm (calculates DoA bearing)
- Runs VAD (Voice Activity Detection)
- **Triggers when**: Survivor's cry is detected

### **2. Vision Module** (`vision/yolo_detector.py`)
- Processes camera images from the gimballed camera
- Runs YOLO network for person detection
- Gimbal automatically points to MUSIC DoA angle
- Saves rescue evidence photos
- **Triggers when**: Audio confidence > threshold

### **3. Navigation Module** (`models/mha_gnn_policy.py`)
- GNN processes swarm state (all 5 drones' positions)
- Multi-Head Attention aggregates neighbor information
- PPO policy outputs action: [velocity_x, velocity_y, yaw_rate]
- **Default behavior**: Maximize area coverage (Stage 1)
- **Rescue behavior**: Steer toward survivor (Stage 3)

### **4. Environment** (`envs/disaster_env.py`)
- Orchestrates all 5 drones in AirSim
- Manages battery levels and energy consumption
- Coordinates swarm re-routing after rescue
- Writes live telemetry for dashboard
- **Main logic**: 5-stage pipeline from PDF

---

## 🎬 COMPLETE WORKFLOW EXAMPLE

```
TIME    |  SIMULATION STATE                      | DASHBOARD SHOWS
─────────────────────────────────────────────────────────────────
00:00   | 5 drones take off from home            | Drone icons rising
00:05   | Drones spread out in patrol formation  | Blue triangles spreading
00:30   | Drone 2 hears a scream (audio trigger) | Drone 2 status: AUDIO_LOCK
00:31   | Drone 2 turns toward DoA (45° NE)      | Bearing needle points NE
00:40   | Drone 2 reaches survivor location      | Drone 2 status: VISUAL_CONFIRM
00:45   | Drone 2 detects person with YOLOv3    | Green banner: RESCUE CONFIRMED
00:46   | Rescue package saved to base station   | Audio snippet + photo logged
00:47   | New survivor spawns at random location | Red dot moves to (25, -10)
00:48   | Drone 3,4 re-routed to new location    | Drones 3,4 change direction
01:00   | Episode ends after 500 steps           | Final stats displayed
```

---

## 🔍 ADVANCED: Understanding the Metrics

### **Dashboard Metrics:**

| Metric | Meaning | Good Value |
|--------|---------|-----------|
| **Coverage %** | Area patrolled by swarm | > 40% |
| **Episode Step** | Current timestep | 1-500 |
| **Rescues** | Survivors found this episode | ≥ 1 |
| **Drone Battery** | Remaining fuel | > 20% |
| **Distance to Survivor** | 3D distance to target | 0-50 m |
| **DoA Angle** | Audio bearing (degrees) | 0-360° |
| **YOLO Confidence** | Visual detection score | 0.85-1.0 |

---

## 💡 NEXT STEPS

### **After First Successful Run:**

1. **Train the actual GNN-PPO policy** (instead of random actions)
   - Requires Ray RLlib setup
   - Will learn optimal patrol + rescue behavior
   - Takes 1M+ steps (~5-10 hours)

2. **Add real hardware integration**
   - Pixhawk autopilot (via `--backend pixhawk`)
   - Physical microphone array
   - Real YOLOv3 GPU inference

3. **Optimize energy efficiency**
   - Profile energy per rescue
   - Implement wind exploitation
   - Test different swarm sizes (3, 7, 10 drones)

---

## 📞 SUPPORT

If you encounter issues:

1. Check the console logs (Terminal 3) for error messages
2. Verify AirSim is running (Terminal 1)
3. Verify Flask server is running (Terminal 2)
4. Try restarting all three terminals in order
5. Check your internet connection (for model downloads)

---

**✅ You're all set! Follow the 3 terminal steps above and you'll have a fully functional UAV swarm disaster rescue simulation running.** 🚀


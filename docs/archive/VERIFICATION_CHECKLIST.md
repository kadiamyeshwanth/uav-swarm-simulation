# ✓ VERIFICATION CHECKLIST

Use this checklist to verify your simulation is working correctly.

---

## 📋 PRE-LAUNCH CHECKS

- [ ] Python 3.11 installed
  ```powershell
  python --version
  # Should show: Python 3.11.x
  ```

- [ ] Virtual environment created
  ```powershell
  cd E:\project\uav_swarm_simulation
  .\venv\Scripts\Activate.ps1
  # Should show: (venv) PS E:\project\uav_swarm_simulation>
  ```

- [ ] All dependencies installed
  ```powershell
  pip install -r requirements.txt
  ```

- [ ] AirSim downloaded and extracted
  - Location: `C:\AirSim` or similar
  - File exists: `Blocks.exe` or `Blocks\Blocks.exe`

---

## 🚀 LAUNCH VERIFICATION

### ✅ Step 1: AirSim Started (Terminal 1)

**Expected result:**
```
✅ A 3D window appears with a landscape (Neighborhood environment)
✅ Title bar shows "AirSim"
✅ You can see sky, ground, buildings
```

**Troubleshooting if this fails:**
- [ ] Correct path to Blocks.exe?
- [ ] Extracted ZIP properly?
- [ ] GPU drivers updated?

---

### ✅ Step 2: Dashboard Server Started (Terminal 2)

**Command ran:**
```powershell
cd E:\project\uav_swarm_simulation\dashboard
python server.py
```

**Expected result:**
```
* Running on http://127.0.0.1:5000 (Press CTRL+C to quit)
* Restarting with reloader
```

**Troubleshooting if this fails:**
- [ ] Flask installed? `pip install flask`
- [ ] Port 5000 already in use? Try: `netstat -ano | findstr :5000`

**Browser check:**
- [ ] Opened http://127.0.0.1:5000?
- [ ] Page loads with header "UAV SWARM CONTROL"?
- [ ] Dashboard interface visible (even if data is blank)?

---

### ✅ Step 3: Simulation Training Starts (Terminal 3)

**Command ran:**
```powershell
cd E:\project\uav_swarm_simulation
.\venv\Scripts\Activate.ps1
python run_production.py --backend airsim --episodes 10
```

**Expected console output (in order):**

1. **Startup logs** ✅
   ```
   [HH:MM:SS] __main__ — INFO — ======================================================================
   [HH:MM:SS] __main__ — INFO — UAV SWARM SIMULATION - PRODUCTION MODE
   [HH:MM:SS] __main__ — INFO — Backend: airsim
   ```

2. **Connection logs** ✅
   ```
   [HH:MM:SS] __main__ — INFO — [OK] Backend ready: airsim
   ```

3. **Model loading** ✅
   ```
   [HH:MM:SS] models.yolo_real — INFO — Loading yolov3 from Ultralytics Hub...
   [HH:MM:SS] models.yolo_real — INFO — [OK] yolov3 loaded on device cpu
   ```

4. **Training loop starts** ✅
   ```
   [HH:MM:SS] __main__ — INFO — Starting training loop: 10 episodes
   [HH:MM:SS] __main__ — INFO — Episode 1/10
   ```

5. **Environment reset** ✅
   ```
   [HH:MM:SS] hardware.airsim_backend — INFO — World reset
   [HH:MM:SS] __main__ — INFO — Swarm airborne at -5.0m │ Survivor at (12.34, -5.67)
   ```

---

## 🎮 DURING SIMULATION

### ✅ AirSim Window (Terminal 1)

Check these happen in sequence:

- [ ] **T=0s**: Drones take off from ground
  - You should see 5 quadcopter models rising into the air
  - They're initially clustered but separated by ~10m offsets

- [ ] **T=2s**: Drones reach cruise altitude (-5m) and spread out
  - They're now positioned at safe distances from each other
  - You can see them from above (camera angle)

- [ ] **T=2-5s**: Red dot appears on ground
  - This is the "survivor" location
  - Should be 5-50m away from drone starting positions

- [ ] **T=5-30s**: Drones patrol autonomously
  - They move in patterns (spiral, grid, or random paths)
  - They maintain altitude despite movement
  - Watch the drone positions change on telemetry.json

- [ ] **T=20-60s**: One drone changes direction toward red dot
  - This happens when audio detection triggers
  - Drone should head toward the survivor location

- [ ] **T=45-90s**: Drone hovers over red dot and "scans"
  - Camera should be pointed downward
  - Status should change from PATROL → AUDIO_LOCK → VISUAL_CONFIRM

- [ ] **T=90s+**: Green markers appear, new red dot spawns
  - Rescue confirmed!
  - New survivor location marked with red dot
  - Other drones may re-route toward the new location

---

### ✅ Dashboard (Browser)

Check these real-time updates:

**Header Stats:**
- [ ] Episode number increments (0 → 1 → 2...)
- [ ] Step counter updates (0 → 1 → 2 → ... → 500)
- [ ] Coverage % increases gradually (0% → 5% → 15% → ...)
- [ ] Rescues count increments on successful rescue

**Tactical Map:**
- [ ] 5 blue triangles (drones) appear and move
- [ ] Red star (survivor) appears at random location
- [ ] Green square (home) stays at origin (0, 0)
- [ ] Lines show drone trajectories

**Drone Status Cards:**
- [ ] All 5 drones listed (Drone1, Drone2, etc.)
- [ ] Position values change continuously
- [ ] Battery % decreases over time (100% → 95% → 90%...)
- [ ] Distance to Survivor decreases when drone heads toward it
- [ ] DoA Angle (bearing) updates with audio events
- [ ] Battery bar colors change: GREEN → ORANGE → RED

**Audio Pipeline:**
- [ ] GHDSS Noise Suppression shows ~12 dB value
- [ ] MUSIC DoA Estimation shows bearing angle (0-360°)
- [ ] Needle on compass dial points toward survivor

---

## ✅ END OF EPISODE

**Console output (Terminal 3):**
```
[HH:MM:SS] __main__ — INFO — ============================================================
[HH:MM:SS] __main__ — INFO — Episode 2/10
[HH:MM:SS] __main__ — INFO — ============================================================
...
[HH:MM:SS] __main__ — INFO — Shutdown complete
```

**Expected behavior:**
- [ ] Each episode runs ~60-120 seconds
- [ ] After 10 episodes complete, program exits gracefully
- [ ] No error messages or crashes
- [ ] All log files saved to `logs/` directory

---

## 🚨 ERROR RECOVERY

### Issue: "Connection refused at 127.0.0.1:41451"

**Causes & Fixes:**
- [ ] AirSim not started → Start Terminal 1 first
- [ ] AirSim crashed → Restart it
- [ ] Wrong host/port → Check `config/hardware_config`

**Recovery:**
```powershell
# Terminal 1: Kill and restart AirSim
# (Press Alt+F4 in AirSim window, then restart)

.\Blocks\Blocks.exe -windowed

# Terminal 3: Restart simulation
python run_production.py --backend airsim --episodes 1
```

---

### Issue: "Dashboard shows blank charts"

**Causes & Fixes:**
- [ ] Flask server not running → Start Terminal 2
- [ ] Browser cache stale → Refresh F5 or Ctrl+Shift+R
- [ ] telemetry.json not being written → Check `dashboard/telemetry.json` exists

**Recovery:**
```powershell
# Terminal 2: Restart Flask
Ctrl+C  # Kill current server
python server.py  # Restart

# Browser: Refresh
F5  # Or Ctrl+Shift+R for hard refresh
```

---

### Issue: "Simulation hangs / freezes"

**Causes & Fixes:**
- [ ] AirSim API timeout → Restart AirSim + simulation
- [ ] Python process stuck → Kill process
- [ ] Out of memory → Close other programs

**Recovery:**
```powershell
# Terminal 3:
Ctrl+C  # Kill simulation
# Then restart:
python run_production.py --backend airsim --episodes 1
```

---

## 📊 PERFORMANCE BENCHMARKS

After each successful run, note these metrics:

| Metric | Target | Notes |
|--------|--------|-------|
| **Startup Time** | <10 sec | AirSim connection + model load |
| **Episode Duration** | 60-120 sec | per episode |
| **Rescues per Episode** | 1-3 | varies with drone behavior |
| **Coverage %** | 30-50% | area patrolled |
| **Battery Drain** | 100% → 40-60% | per episode |
| **Dashboard Latency** | <1 sec | telemetry update lag |
| **Memory Usage** | <2 GB | Python + dashboard |

---

## ✅ FULL SYSTEM CHECK

Run this bash/powershell script to verify everything:

```powershell
# Check Python
python --version

# Check venv
.\venv\Scripts\Activate.ps1
pip list | findstr airsim torch ultralytics flask gymnasium

# Check files exist
Test-Path E:\project\uav_swarm_simulation\run_production.py
Test-Path E:\project\uav_swarm_simulation\dashboard\server.py
Test-Path E:\project\uav_swarm_simulation\envs\disaster_env.py

# Check AirSim
Test-Path C:\AirSim\Blocks\Blocks.exe

# Check config
Test-Path E:\project\uav_swarm_simulation\config\config.yaml
```

---

## 🎯 SUCCESS CRITERIA

Your simulation is **working correctly** if:

✅ AirSim window shows 5 drones flying  
✅ Drones spawn at different locations  
✅ Red survivor marker appears  
✅ Drones react to audio events  
✅ Dashboard updates live  
✅ Console logs flow without errors  
✅ Episodes complete (500 steps or early termination)  
✅ New episode starts automatically  
✅ No crashes after 10 episodes  

---

## 📝 LOG LOCATION

If something fails, check these log files:

```powershell
# Latest logs
Get-ChildItem logs/ | Sort-Object LastWriteTime -Descending | Select-Object -First 5

# View specific log
cat logs/training_log_*.txt
```

---

**If all checks pass, you're ready to train the GNN-PPO agent!** 🚀


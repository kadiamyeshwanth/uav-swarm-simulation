# ⚡ QUICK START - 3 Steps to Launch

## Your simulation is READY. Follow these 3 commands:

---

### 🔷 **TERMINAL 1: Start AirSim**
```powershell
cd C:\AirSim
.\Blocks\Blocks.exe -windowed
# Wait 10 seconds for it to load
```

Status: ✅ You should see a 3D landscape window appear

---

### 🔷 **TERMINAL 2: Start Dashboard**
```powershell
cd E:\project\uav_swarm_simulation
.\venv\Scripts\Activate.ps1
cd dashboard
python server.py
```

Status: ✅ You should see: `Running on http://127.0.0.1:5000`

Then **open http://127.0.0.1:5000 in your browser**

---

### 🔷 **TERMINAL 3: Run Simulation**
```powershell
cd E:\project\uav_swarm_simulation
.\venv\Scripts\Activate.ps1
python run_production.py --backend airsim --episodes 10
```

Status: ✅ Simulation starts! Drones take off in the AirSim window, dashboard updates live

---

## 📊 What to expect:

✅ 5 drones take off and spread out  
✅ Red dot spawns somewhere (the "survivor")  
✅ Drones patrol and search for the survivor  
✅ When audio triggers, one drone heads toward the DoA bearing  
✅ Dashboard shows live positions, battery, DoA angle  
✅ When visual confirmed → rescue completes!  
✅ New survivor spawns, cycle repeats  

---

## ❗ Common Issues:

| Issue | Fix |
|-------|-----|
| "AirSim not found" | Make sure Terminal 1 is running BEFORE Terminal 3 |
| Dashboard blank | Refresh browser (F5) or restart server |
| Frozen simulation | Press Ctrl+C and restart |

---

## 📖 Full Guide

See `COMPLETE_SETUP_GUIDE.md` for detailed setup, troubleshooting, and advanced options.

---

**That's it! Launch all 3 terminals and watch your swarm rescue survivors autonomously.** 🚁✨

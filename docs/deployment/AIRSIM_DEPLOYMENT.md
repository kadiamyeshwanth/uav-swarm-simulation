# AirSim Deployment Guide

## Quick Start (3 Steps)

### Step 1: Download AirSim Executable

1. Go to: https://github.com/Microsoft/AirSim/releases
2. Download **AirSim.zip** (Windows, 1-2 GB)
3. Extract to: `C:\AirSim\` (or your preferred location)

### Step 2: Configure Settings

Create `C:\AirSim\settings.json`:

```json
{
  "SeeDocsAt": "https://microsoft.github.io/AirSim/settings/",
  "SettingsVersion": 1.2,
  "SimMode": "Multirotor",
  "ClockSpeed": 1.0,
  "Vehicles": {
    "Drone1": {
      "VehicleType": "SimpleFlight",
      "X": 0, "Y": 0, "Z": -5
    },
    "Drone2": {
      "VehicleType": "SimpleFlight",
      "X": 50, "Y": 0, "Z": -5
    },
    "Drone3": {
      "VehicleType": "SimpleFlight",
      "X": -50, "Y": 0, "Z": -5
    },
    "Drone4": {
      "VehicleType": "SimpleFlight",
      "X": 0, "Y": 50, "Z": -5
    },
    "Drone5": {
      "VehicleType": "SimpleFlight",
      "X": 0, "Y": -50, "Z": -5
    }
  },
  "DefaultVehicleConfig": "SimpleFlight"
}
```

### Step 3: Run Simulation

**Terminal 1** - Start AirSim:
```powershell
cd C:\AirSim
.\AirSim.exe -windowed
```

Wait 30-60 seconds for environment to load. You should see 5 drones spawned.

**Terminal 2** - Run Training:
```powershell
cd e:\project\uav_swarm_simulation
.\venv_fresh\Scripts\Activate.ps1
python training/train_gnn_swarm.py --episodes 50
```

## Troubleshooting

| Problem | Solution |
|---------|----------|
| "ConnectionRefused" | AirSim not running - start AirSim.exe first |
| "Timeout waiting for vehicles" | Wait longer (60+ seconds), increase timeouts in code |
| Drones not spawning | Check settings.json syntax, verify drone names match code |
| Slow performance | Reduce `ClockSpeed` to 0.5 in settings.json |
| "Import airsim" fails | Install: `pip install airsim` |

## Expected Output

```
[Trainer] Initializing environment...
[Trainer] Waiting for AirSim connection...
[OK] Connected to AirSim! 5 drones ready
[EP   1] Reward:  567.42 | Avg(10):  567.42 | Steps: 800
...
[SUCCESS] Training completed!
```

## Advanced Options

```powershell
# Train longer
python training/train_gnn_swarm.py --episodes 200

# Use GPU
python training/train_gnn_swarm.py --episodes 50 --device cuda

# Run faster AirSim
.\AirSim.exe -windowed -high
```

## Next Steps

1. Monitor reward learning curve
2. Analyze GNN attention weights
3. Compare with mock mode baseline (mock: ~635, real: TBD)
4. Save models for deployment

---
See [training/train_gnn_swarm.py](training/train_gnn_swarm.py) for full options.

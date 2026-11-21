# SwarmSAR — UAV swarm search and rescue in AirSim

Five drones search a LandscapeMountains map in Microsoft AirSim for survivors. They patrol, lock on to a survivor's voice, call two helpers, confirm with the camera, and send a rescue package to the base station.

> **Project status (honest summary).** This repository is being rebuilt so that every method in the SwarmSAR papers really exists in code and every reported number comes from a logged run. See [`PROJECT_PLAN.md`](PROJECT_PLAN.md) for the plan and [`PAPER_VS_CODE.md`](PAPER_VS_CODE.md) for the gap analysis that started it.
>
> **Done: WP-0 (clean-up and foundations).** Still simplified until later work packages:
> - The patrol is a scripted star sweep; the GNN-PPO agent is not trained yet (WP-4).
> - Audio (GHDSS/MUSIC/VAD) is a parametric model, not signal processing (WP-2).
> - The camera check is a distance-based stand-in for YOLO, because the current map has no people in it (WP-1, WP-3).

## What works today

| Part | Status |
|---|---|
| 5-drone AirSim mission loop (`swarmsar/env/disaster_env.py`) | Runs end to end on the packaged LandscapeMountains map |
| Shared world frame for all drones | Converts each drone's spawn-relative AirSim pose |
| Audio lock → reroute 2 nearest free drones → camera confirm → rescue package | Works, using sensor estimates only (no ground-truth shortcuts) |
| Battery delegation (< 20 % hovers; nearest drone > 40 % takes over) | Works |
| Tk mission control (`python -m swarmsar.ui.mission_control`) | Works; UI updates are thread-safe |
| Web dashboard (`python -m swarmsar.ui.dashboard.server`, http://localhost:5000) | Works |
| Tests (`pytest`) | Unit + mission-logic tests run without Unreal (a fake AirSim client); one live test runs when AirSim is up |

## Setup (Windows, Python 3.11)

```powershell
python -m venv venv_fresh
.\venv_fresh\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install --no-build-isolation --no-deps airsim==1.8.1
pip install --no-deps -e .
```

- **AirSim settings:** copy `unreal/settings/settings_5drones.json` to `%USERPROFILE%\Documents\AirSim\settings.json`.
- **Where outputs go:** run outputs (telemetry, rescue packages, checkpoints, logs) go to `outputs/`, or to the folder named by `SWARMSAR_OUTPUT_DIR`. Use that variable to put them on a larger drive:

```powershell
$env:SWARMSAR_OUTPUT_DIR = "D:\swarmsar_outputs"
```

## Run

Start the LandscapeMountains map first (AirSim listens on 127.0.0.1:41451). Then use one of these:

```powershell
python -m swarmsar.ui.mission_control
```

```powershell
python -m swarmsar.ui.dashboard.server
```

```powershell
python scripts/train_mha.py --episodes 100
```

## Test and lint

```powershell
python -m pytest
```

```powershell
python -m ruff check swarmsar scripts tests
```

## Layout

```
swarmsar/
  env/          DisasterEnv mission logic, sensors, movement
  sim/          AirSim connection (+ msgpack shim) and coordinate frames
  perception/   audio model, simulated detector, real YOLO wrapper (not wired in yet)
  agents/       GNN-PPO (untrained, rewritten in WP-4) and MHA-PPO
  hardware/     backend interface, AirSim backend, PX4 backend (stub until WP-6)
  reporting/    rescue packages, metrics logger
  ui/           Tk mission control, Flask dashboard
  paths.py      all output locations
scripts/        entry points (training)
tests/          pytest suite with a fake AirSim client
unreal/         AirSim settings templates
weights/        YOLO weights (not in git, see weights/README.md)
```

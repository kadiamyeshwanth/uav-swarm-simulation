# UAV Swarm Simulation — Project Handoff Notes

> **Purpose of this file:** a full summary of what is known about this codebase, so another AI or developer can carry on without re-studying it from scratch.
> **Written:** 2026-11-21, from a full read of the source code, configs, scripts, tests, checkpoints, logs and the live AirSim settings.
> **Status:** analysis only. **No project files have been changed** (except adding this file).
> **Trust rule:** the `README.md` and most of `docs/` describe what was *planned*, not what *exists*. Go by the code and this file, not the docs.

---

## 1. What the project is

A 5-drone search-and-rescue swarm simulated in **Microsoft AirSim** (Unreal Engine, map "LandscapeMountains"). Three victims are spawned at random each episode. The intended pipeline (and the one the paper describes):

1. **Patrol** — each drone sweeps its own 72° sector of the map ("star-sweep").
2. **Audio lock** — a drone "hears" a survivor (simulated GHDSS → MUSIC → VAD acoustic chain) and homes in on the direction of arrival (DoA).
3. **Swarm cooperation** — the 2 nearest free drones are rerouted to the estimated victim position; a drone under 20% battery hovers and hands its task to the nearest healthy drone (above 40%).
4. **Visual confirm** — the gimbal camera turns to the DoA bearing, a "YOLO" check confirms the person, and a **rescue package** (position + image + audio data) is written to `results/rescue_packages/` and logged to a "base station" file.
5. A **GNN-PPO** policy (graph neural network + PPO reinforcement learning) is supposed to drive the drones.

A Flask dashboard and a Tkinter "mission control" UI show live telemetry.

Owner context: this is a student project (roll number S20230010111). There is a **conference paper and a journal paper** about it at:
- `D:\my project\Additional Project\Yeshwanth_S20230010111_conference.pdf`
- `D:\my project\Additional Project\Yeshwanth_S20230010111_journal.pdf`

**The comparison of those papers against the code has NOT been done yet** (see §10).

---

## 2. Repository map

| Area | Files | Notes |
|---|---|---|
| Environment (the core) | `envs/disaster_env.py` (994 lines) | Contains almost all the real behaviour (scripted). |
| | `envs/sensors.py` | LiDAR, distance, IMU, GPS, magnetometer wrappers around AirSim. |
| | `envs/smooth_movement.py` | Velocity-command wrapper with damping. |
| Hearing | `audio/audio_module.py` → `AudioSimulator` | Math model, not real signal processing. |
| Seeing | `vision/yolo_detector.py` → `YoloDetector` | **Simulated** (confidence from distance). This is what the env uses. |
| | `models/yolo_real.py` → `YOLOv3Real`, `ModelManager` | Real ultralytics YOLO; loaded by `run_production.py` but **never used by the env**. |
| Rescue records | `results/rescue_package.py` → `RescuePackageManager` | Writes `metadata.json`, `audio_data.json`, evidence PNG, flag file. |
| | `results/metrics_logger.py` → `MetricsLogger` | CSV + seaborn plots. |
| Policies | `models/unified_gnn_ppo_agent.py` → `UnifiedGNNPPOAgent` | The "GNN-PPO" agent. **Does not train** (see §5). |
| | `models/gnn_swarm_modules.py` | `GNNCommunicationLayer` (GATConv), `RescueBroadcastModule`, `TaskAllocationModule`, `ObstacleAwarenessModule`. |
| | `models/mha_gnn_policy.py` → `SwarmPPOAgent` | Simpler MLP-"GNN" + multi-head attention actor. **The only agent with a working PPO update.** |
| | `models/gnn_policy.py`, `models/rllib_gnn.py` | RLlib path — broken (see §6). |
| Graphs | `utils/graph_builder.py` → `SwarmGraphBuilder`, `PipelineGraphBuilder` | Builds PyG graphs; used only by `train_gnn_swarm.py`. |
| Training | `training/train_mha.py` | Real AirSim training of `SwarmPPOAgent`. |
| | `training/train_gnn_swarm.py` | AirSim (or inline mock) training of `UnifiedGNNPPOAgent`. |
| | `training/train_gnn_mock.py` | Random-data mock env; no learning. |
| | `training/train.py`, `training/rllib_config.py` | RLlib — broken. |
| 3D demo | `simulation/3d_airsim/run_3d_demo.py` | Tkinter mission-control UI. **The main working demo.** |
| 2D sim | `simulation/2d_web/*` | Pygame GUI, Flask web sim, training script, analysis page. Imports are broken after a folder move. |
| Dashboard | `dashboard/server.py`, `dashboard/templates/index.html`, `dashboard/static/*` | Reads `dashboard/telemetry.json` (written each env step) and `results/`. |
| | `dashboard/demo_dashboard.py` | Generates synthetic telemetry so the dashboard works without AirSim. |
| Production layer | `run_production.py`, `hardware/*`, `config/config_manager.py`, `config/*.yaml`, `logging_config.py` | Mostly scaffolding (see §6). |
| Deploy | `Dockerfile`, `docker-compose.yml`, `kubernetes/*`, `deploy.sh`, `setup_production.py` | Never verified to work; docker-compose references an `airsim:latest` image that doesn't exist publicly. |
| Scripts | `scripts/generate_analysis_data.py`, `scripts/gen_analysis_html.py`, `scripts/demo.py`, `scripts/run_simulation.py` | See §5 point 4 about the analysis data. |
| Tests | `tests/test_production.py` + several `verify_*`/`TEST_*` scripts | 11 pass, 5 fail (§8). |
| Not in git | `checkpoints/`, `weights/` (yolov3u.pt, yolov8n.pt, yolov8s.pt), `logs/`, `results/`, `venv/`, `venv_fresh/` | All gitignored. |

---

## 3. How the main pieces actually work

### 3.1 `DisasterEnv` (`envs/disaster_env.py`)
- **Not a Gym env.** It is a plain class with `reset()` / `step(action_dict)` returning per-drone dicts. It does not subclass `gym.Env` or RLlib `MultiAgentEnv`.
- Connects to AirSim at `127.0.0.1` in `__init__`; calls `sys.exit(1)` if AirSim isn't running.
- Constants: `CRUISE_ALT=-25` (25 m up, NED), `MAX_SPEED=15`, `PATROL_SPEED=12`, `PATROL_RADIUS=140`, `SEPARATION_DIST=14`, `BATTERY_DELEGATE=20`, `BATTERY_HEALTHY=40`, `N_REROUTE_DRONES=2`, `max_steps=1500`, `grid_size=150`, cell 2 m.
- **Observation per drone (24 values):** ego `[x, y, z, vx, vy, vz, battery, search_state, doa_angle, lidar_left, lidar_center, lidar_right]` + 4 neighbours × `(x, y, z)` sorted by drone ID.
- **Action per drone (3 values):** `[vx, vy, yaw_rate]` in [-1, 1].
- **Step logic (priority order per drone):** battery-delegated → skip; collision-recovering → hover; rerouted → `_execute_reroute`; audio-locked → `_execute_audio_lock_nav`; else **scripted star-sweep patrol**. In patrol the policy action only adds `action * 3 m/s` drift plus yaw rate (lines ~336–405).
- **Reward:** `(50 - dist_to_nearest_victim) * 0.1`, minus `0.005 * speed²`, minus 5 if altitude outside [-15, -2], +200 on rescue, −100 on collision.
- **Rescue:** when within 15 m of a victim, `_attempt_visual_confirmation` points the camera, grabs an image, calls `YoloDetector.process_frame`; confirmed if confidence ≥ 0.85 (i.e. distance ≤ 10 m).
- Writes `dashboard/telemetry.json` every step.
- Collision → teleports drone up 10 m, 15 steps of hover, and **ends the episode for everyone** (`dones["__all__"] = any(...)`).

### 3.2 Audio (`audio/audio_module.py`)
- Detectable if distance ≤ `acoustic_radius` (env uses 60 m).
- Signal power = 1/r²; propeller noise = random model; GHDSS = subtract 12 ± 1.5 dB; SNR computed from those.
- "MUSIC DoA" = **true bearing + Gaussian noise** (5° scaled by SNR). There is no actual MUSIC, no microphone signals, no covariance matrix.
- "VAD" = energy and SNR thresholds on the modelled numbers.

### 3.3 Vision (`vision/yolo_detector.py`)
- Unpacks the AirSim image bytes (only to check it isn't empty), then confidence = 0.99 if ≤5 m, 0.85 if ≤10 m, 0.60 if ≤15 m, else 0.10, with an off-axis penalty.
- The code's own docstring says no human model exists in the map, so real YOLO would always return nothing.
- Saves the actual camera frame as a PNG (hand-written PNG encoder).

### 3.4 Agents
- **`UnifiedGNNPPOAgent`**: GATConv communication layer (64 hidden, 4 heads, edges if distance < 300 m, edge features `[distance, signal]`) → multi-head-attention actor → Gaussian action. Critic is a separate MLP on raw obs. Auxiliary modules (rescue broadcast, task allocation, obstacle awareness) run but are never trained.
- **`SwarmPPOAgent`** (`mha_gnn_policy.py`): ego(12)/neighbour(12) linear projections fused → 4-head attention → actor; MLP critic; real clipped-PPO update with per-drone Monte-Carlo returns, K=4 epochs, grad clip 0.5.

---

## 4. How to run things

**Python environment:** use `venv_fresh` (Python 3.11.9). It has torch 2.11 CPU, torch_geometric 2.7, flask 3.1, flask_cors, ultralytics 8.4, ray 2.54, gymnasium, pygame, pandas, seaborn, PyYAML.
- `airsim` and `msgpackrpc` are **not** in `venv_fresh`; they're in the global user site-packages at `C:\Users\kadia\AppData\Local\Packages\PythonSoftwareFoundation.Python.3.11_qbz5n2kfra8p0\LocalCache\local-packages\Python311\site-packages`. `run_3d_demo.py` injects that path into `sys.path` (hardcoded, machine-specific).
- The old `venv` folder is nearly empty (only numpy/pandas/seaborn/matplotlib).

**Live AirSim settings:** `C:\Users\kadia\Documents\AirSim\settings.json` (different from `config/AirSim_settings.json` in the repo). Five SimpleFlight drones spawned at Y = 0, 3, 6, 9, 12 with Barometer, IMU, GPS and camera "0". **No LiDAR and no distance sensor.**

**Entry points:**
```bash
# Main 3D demo (start Unreal/AirSim in Play mode first)
./venv_fresh/Scripts/python.exe simulation/3d_airsim/run_3d_demo.py

# Real PPO training in AirSim (the only one that learns)
./venv_fresh/Scripts/python.exe training/train_mha.py

# Dashboard (reads telemetry.json written by the env)
./venv_fresh/Scripts/python.exe dashboard/server.py        # http://localhost:5000
./venv_fresh/Scripts/python.exe dashboard/demo_dashboard.py # no AirSim needed

# Tests
./venv_fresh/Scripts/python.exe -m pytest tests/test_production.py -q
```
`run_production.py --mode train` runs the env with **random actions** (no learning).

---

## 5. Critical findings (what is real vs not)

1. **Swarm behaviour is hand-coded rules, not learned.** Patrol, audio homing, rerouting, battery delegation and separation are all fixed logic in `disaster_env.py`. The policy only nudges patrol velocity by up to ±3 m/s.
2. **The GNN-PPO agent has never trained.**
   - `UnifiedGNNPPOAgent.update()` computes returns, runs a loop that only prints `"[PPO] Epoch …"`, and clears buffers. **No loss, no backward, no optimizer step.**
   - `_build_graph()` returns `x = torch.zeros(N, obs_dim)`, so the GNN gets **all-zero node features**; only edge attributes carry information.
   - `train_gnn_mock.py` and `train_2d_gnn_ppo.py` never call `update()` at all.
   - **Verified:** in `checkpoints/`, `gnn_2d_ep_5.pth` == `gnn_2d_ep_100.pth` and `gnn_mock_ep_5.pth` == `gnn_mock_ep_100.pth` (identical weights).
   - The 3D demo creates a fresh `UnifiedGNNPPOAgent` and **loads no checkpoint**.
   - With the real env, `train_gnn_swarm.py` would also crash at the critic: obs are 24-dim but the agent's critic expects 9.
3. **Only `SwarmPPOAgent` (via `train_mha.py`) actually updates weights** (`mha_ppo_ep_10` ≠ `mha_ppo_ep_70`). Its logs (`logs/training_log_*.txt`, `results/training_metrics.csv`) show **0 rescues** in every logged episode. Updates happen every 300 steps mid-episode with no value bootstrap.
4. **The benchmark comparison is fabricated.** `scripts/generate_analysis_data.py` creates the "Standard Lawnmower / Independent PPO / GNN Vision-only / Proposed GNN Audio-Visual" results using `random.gauss` around **hand-picked means** (e.g. proposed time-to-rescue 85 vs lawnmower 350). These feed `simulation/2d_web/templates/analysis_data.json` and `analysis.html`, which the 3D demo opens as "Research Analysis". None of it comes from running anything. **If any paper figures or tables use this data, that is a serious academic-integrity issue.**
5. **Audio and vision are formulas**, not real GHDSS/MUSIC/VAD or real YOLO inference (§3.2, §3.3). The real-YOLO class exists but isn't wired in.
6. **README performance tables** (latency, FPS, episodes/hour, "93.3% audio-visual fusion accuracy", scaling numbers) have no code or logs behind them.
7. Rescue packages that exist (`results/rescue_packages/`, 25 folders, Apr 9 – May 1 2026) came from the scripted logic, always with YOLO confidence 0.85 or 0.99.

---

## 6. Broken or stub components

- **Pixhawk backend** (`hardware/pixhawk_backend.py`): every method logs "not implemented" and returns False/None.
- **AirSim backend** (`hardware/airsim_backend.py`): implemented but **not used** — `DisasterEnv` talks to AirSim directly; `run_production.py` never calls `_create_backend()`.
- **`run_production.py --mode inference`** will crash: it uses `self.backend.drone_ids` but `self.backend` is always `None`.
- **RLlib path is dead:**
  - `models/rllib_gnn.py` imports `GNNPolicyNetwork, NUM_AGENTS, OBS_DIM` from `models/gnn_policy.py`, which don't exist → ImportError.
  - `models/gnn_policy.py::GNNPolicy.forward` slices `obs[i, 10:25].view(5, 3)` on a 24-dim obs and builds 6 nodes but indexes ego nodes with step 5 → wrong.
  - `DisasterEnv` isn't an RLlib `MultiAgentEnv`.
- **2D sim imports broken:** `train_2d_gnn_ppo.py` and `web_server.py` import `simulation.sim_2d_environment` / `simulation.sim_2d_gui`, but the files are in `simulation/2d_web/` (and `2d_web` isn't a valid Python package name). `simulation/__init__.py` has the same problem. `launcher.py` calls `simulation/train_2d_gnn_ppo.py`, which no longer exists at that path.
- **2D env:** rescue sites are created once in `__init__` and never re-randomised on `reset()`.
- **Docker/K8s/docker-compose:** written but never verified; base image is CUDA while the venv is CPU-only.

---

## 7. Bugs in `envs/disaster_env.py` (with locations)

| # | Where | Problem |
|---|---|---|
| 1 | `_attempt_visual_confirmation`, ~lines 563–598 | After the victim-matching loop, `vx, vy` are leftover loop variables. If no victim matched within 15 m they hold the **last victim's** coordinates, so the print, `save_package(survivor_xy=…)` and `infos["survivor_xy"]` can record the wrong victim. A rescue package is also saved even when `rescued_idx == -1` or the victim was already rescued (duplicates). |
| 2 | `step`, ~line 479 | Altitude penalty fires when `z > -2 or z < -15`, but cruise altitude is −25, so **−5 every step for every drone**. |
| 3 | Throughout | `search_state == 2.0` ("VISUAL_CONFIRM") is checked in places but **never set**. |
| 4 | `step`, ~line 506/518 | Any one collision ends the episode for all 5 drones. |
| 5 | Coordinate frames | AirSim reports each drone's position relative to **its own spawn point** (Y = 0, 3, 6, 9, 12 in the live settings). The env treats them as one shared frame for separation, rerouting, victims and coverage → errors up to 12 m. `SPAWN_OFFSETS` in `reset()` are also applied in each drone's local frame. |
| 6 | Sensors | No LiDAR/distance sensor in the live settings, so `obstacle_level()` is always 0, `evasion_vector()` is (0,0), clearance is 99 → **obstacle avoidance and terrain following never activate**. `_get_lidar_data` also hardcodes `"LidarSensor1"`. |
| 7 | `_execute_reroute`, ~line 748 | Calls `_compute_terrain_z(drone, px)` with the x position as altitude (then recomputes correctly on the next line — harmless leftover). |
| 8 | `step` audio lock, ~line 462 | Estimated victim position uses `dist_surv`, the **true** distance to the nearest victim — the drone "cheats" with ground truth. |
| 9 | `_write_telemetry` | `survivor_pos` / `dist_to_surv` use only the first active victim, not each drone's nearest. |
| 10 | `reset()` | `simDestroyObject("Victim_i")` is called on rescue but victims are drawn with `simPlotPoints` (not spawned objects), so it does nothing; persistent markers are not removed. |

Other code smells: `run_3d_demo.py` updates Tkinter widgets from a background thread (not thread-safe); `run_production.py` monkey-patches `pathlib.Path.exists` globally; `env.max_steps` is 1500 while trainers assume 800.

---

## 8. Tests and repo hygiene

- `tests/test_production.py`: **11 passed, 5 failed** (run 2026-11-21 with `venv_fresh`). Failures:
  - `test_directory_structure`, `test_configuration_files`: use `Path(__file__).parent` which is now `tests/`, not the project root (tests were moved).
  - `test_airsim_backend_initialization`, `test_config_to_backend_pipeline`: `airsim` not installed in `venv_fresh`.
  - `test_logging_setup`: Windows `PermissionError` on a locked log file.
- `results/` is **gitignored but contains source code** (`rescue_package.py`, `metrics_logger.py`, `__init__.py`). A fresh clone is missing a module `DisasterEnv` imports → crash.
- The last line of `.gitignore` (`venv_fresh/`) was saved as UTF-16 (`v e n v _ f r e s h /`), so it doesn't work and `venv_fresh/` shows as untracked.
- `config/AirSim_settings.json` in the repo is outdated vs the live one (all drones at 0,0,0; no sensors).
- Git: a single commit (`8cbcade Initial commit`) on `main`.
- `requirements.txt` misses `flask_cors`, `pygame`, `seaborn`, `matplotlib`, `msgpack-rpc-python`.

---

## 9. What is genuinely working

- The **3D demo** runs end to end in AirSim: drones take off, sweep, lock on, reroute, confirm and write rescue packages; the Tkinter UI shows the tactical map, audio panel, battery and GNN-edge counts.
- `RescuePackageManager` and the evidence image saving work.
- The Flask **dashboard** works (live with the env, or with `demo_dashboard.py`).
- `SwarmPPOAgent`'s PPO update is a correct, standard implementation.
- `GNNCommunicationLayer` and friends are valid PyTorch Geometric modules — they just aren't fed real data or trained.
- `ConfigManager`, `logging_config`, `ModelManager` work as utilities.

---

## 10. Pending tasks (not done yet)

1. **Compare the two papers against the code.** The PDFs are at `D:\my project\Additional Project\` (see §1). Text extraction hadn't been done when this file was written (the PDF page-render tool wasn't available; plan was to use `pypdf`). For each claim in the papers — method, architecture, hyperparameters, results, figures, tables — record whether the code implements it, partly implements it, or doesn't. Pay special attention to any result numbers that match the fabricated benchmark in §5 point 4.
2. Decide with the owner what the goal is: (a) make the code match the papers honestly, (b) fix the papers to match the code, or (c) a mix.
3. Likely technical work, in rough priority:
   - Give `UnifiedGNNPPOAgent` a real PPO update and real node features, or switch to `SwarmPPOAgent`.
   - Let the policy control more than ±3 m/s drift if the claim is "learned coordination".
   - Replace the fabricated benchmark with real runs of real baselines (lawnmower, independent PPO, etc.).
   - Fix the env bugs in §7 (frames, victim-coordinate bug, altitude penalty, sensors).
   - Fix broken imports/paths (§6), move source out of `results/`, fix `.gitignore`, fix tests.

# SwarmSAR — Completion Plan

| | |
|---|---|
| **Document** | Project completion plan v1.0 |
| **Date** | 2026-11-21 |
| **Owner** | Yeshwanth Kadiam |
| **Inputs** | `PROJECT_HANDOFF.md` (code audit), `PAPER_VS_CODE.md` (paper-vs-code gap analysis), conference + journal manuscripts |
| **Status** | Draft — decisions A, B, D, E agreed; C, F, G, H open (§11) |

---

## 1. Goal

Build every method described in the SwarmSAR conference and journal papers **for real**. Then run a proper, reproducible evaluation that finds which configuration works best, and use those measured results to write a new conference paper.

### 1.1 Guiding principles

1. **Every number comes from a run.** Each table and figure in the new paper is produced by a script, from logged raw data, for a fixed config and seed set. No hand-entered results.
2. **Paper and code describe the same system.** Where the old papers describe something that is unsound or not needed (§11), we change the method and record why. We don't fake it to match the text.
3. **Delete before adding.** Dead, broken and misleading code goes first, so the new work is built on a clean base.
4. **Each module is tested on its own** (unit tests with known answers) before it joins the full system.
5. **Small, reviewable milestones.** One branch per work package, merged only when its acceptance criteria pass.

### 1.2 Out of scope

- Real outdoor flight on physical drones. The hardware path is validated in **PX4 SITL** (software-in-the-loop) only.
- Real microphone hardware. The audio is a **signal-level simulation** (real waveforms, real DSP), not field recordings from a drone.
- Real thermal hardware. Thermal is the AirSim infrared camera plus a physical temperature/attenuation model.

All three are stated as limitations in the new paper.

---

## 2. Constraints

| Resource | Value | Impact |
|---|---|---|
| GPU | RTX 3050 Laptop, **6 GB VRAM** | YOLO inference/fine-tuning fine at batch 8–16, 640 px. GNN-PPO training fine. Rendering 10 drones with cameras in UE will be heavy. |
| CPU / RAM | i5-13450HX, **16 GB RAM** | Unreal Editor + AirSim + training together is tight. Experiments run on a **packaged build**, not inside the editor. |
| Disk | C: 16 GB free · D: 98 GB free · E: 13 GB free | UE 4.27 (~40 GB) and the map project go on **D:**. Visual Studio needs ~8 GB of shared components on C:. Experiment images/logs must go to D:, because E: is nearly full. |
| Software | No Visual Studio. CMake, Git and Python 3.11/3.12 present. WSL has only `docker-desktop`. | Install VS 2022 Build Tools (C++), an Ubuntu WSL distro (for PX4, on D:), and Epic Games Launcher. |
| Simulator | Only a packaged `LandscapeMountains.exe` today (no people in the scene) | Rebuild the map in UE 4.27 with human models (WP-1). |
| AirSim | Microsoft AirSim is archived; last release 1.8.1 targets UE 4.27 | Use **AirSim 1.8.1 source** to match the existing Python client. Colosseum (community fork) is the fallback. |

---

## 3. Target architecture

```
swarmsar/                       ← single installable Python package (src layout)
├── sim/          AirSim connection, world-frame transforms, scene control (weather, time of day, humans)
├── env/          SwarmSAREnv (mission logic, rewards, metrics) + FastEnv (headless kinematic twin for training)
├── perception/
│   ├── audio/    signal synthesis → GHDSS → MUSIC → VAD   (real DSP on 4-ch 16 kHz waveforms)
│   ├── vision/   YOLO (v3u / v8) inference, Wiener deblur, Lucas-Kanade optical flow
│   └── thermal/  infrared-camera blob detector + temperature/attenuation model
├── fusion/       EKF (UAV state) + target localiser (DoA bearings from one or more UAVs)
├── energy/       linear model (conference) and Shepherd LiPo model (journal), payload/hover power
├── comms/        Gilbert-Elliott channel with delay/loss between drones
├── swarm/        task allocation (Algorithm 1), battery delegation, separation
├── agents/       GNN-PPO (3×GAT, MAPPO centralised critic), MLP-PPO, baselines (A*, lawnmower, random, centralised)
├── hardware/     backend interface · AirSim backend · PX4/MAVLink backend
├── eval/         experiment runner, metrics, statistics, latency profiler, figure generation
└── ui/           Flask dashboard + Tk mission control (kept, re-wired)
configs/          one YAML per experiment (fully defines a run)
scripts/          entry points: train, evaluate, run_sweep, make_figures, make_tables
tests/            pytest: unit + integration
unreal/           map build notes, Python editor scripts for placing humans, settings.json templates
```

**Design rules**
- The env talks to AirSim **only** through the hardware backend. That is what makes the "same code on AirSim or PX4" claim true.
- Every component can be switched on or off from config, which is how ablations and baselines run.
- **One world frame.** Each drone's local NED pose is converted using its spawn offset. This fixes handoff bug §7-5.

---

## 4. Work packages

Each work package (WP) has tasks, deliverables and **"done when"** acceptance criteria. Estimates are working days of focused effort with me doing the implementation. Your time is mostly runs, reviews and the steps that need your accounts.

### WP-0 Clean-up and foundations (≈3 days)

**Delete** (git history keeps copies):
- Docker/K8s: `Dockerfile`, `docker-compose.yml`, `kubernetes/`, `deploy.sh`, `setup_production.py`
- Broken RLlib path: `models/rllib_gnn.py`, `models/gnn_policy.py`, `training/train.py`, `training/rllib_config.py`
- 2D simulator: all of `simulation/2d_web/`, `simulation/__init__.py`, `simulation/README.md`
- Fake benchmark: `scripts/generate_analysis_data.py`, `scripts/gen_analysis_html.py`, `analysis.html`, `analysis_data.json`
- Training scripts that never learned: `training/train_gnn_mock.py`, `dashboard/demo_dashboard.py` (fake telemetry)
- Stale verify scripts: `tests/TEST_FIXES.py`, `tests/VERIFY_FIXES.py`, `tests/verify_phase*.py`
- All of `docs/` (it describes a system that doesn't exist; new docs are written in WP-8)
- Old `venv/`, root `yolov3u.pt` duplicate, the identical untrained `gnn_2d_*` / `gnn_mock_*` checkpoints, stray `__init__.py` at repo root

**Fix and restructure:**
- Move `results/rescue_package.py` and `metrics_logger.py` into the package. Make `results/` output-only and point it at D:.
- Fix `.gitignore` (the UTF-16 last line). Write one pinned `requirements.txt` / `pyproject.toml` including CUDA torch.
- Fix the env bugs from handoff §7: world frames, the wrong-victim coordinates in rescue packages, duplicate packages, the altitude penalty, the unused `VISUAL_CONFIRM` state, episode-ending on any collision, and ground-truth leaking into DoA position estimates. Also remove the global `Path.exists` monkey-patch.
- Replace the hardcoded `sys.path` injection with `airsim` installed in the venv.
- Set up pytest, ruff (lint) and a `make check`-style script.

**Done when:**
- The repo contains only code used by the final system.
- `pytest` passes.
- The current 3D demo still runs end to end on the existing exe.
- A fresh clone + install works.

### WP-1 Simulation environment: Unreal 4.27 + AirSim (≈5–7 days, mostly install/build time)

| Step | Who |
|---|---|
| Free up C: space if needed; install VS 2022 Build Tools (C++ workload, Win10/11 SDK) | me (scripted), you approve UAC |
| Install Epic Games Launcher, **sign in / create Epic account**, install UE 4.27 to D: | **you** (sign-in), I guide each click |
| Get the free "Landscape Mountains" sample from the Epic Learn tab, create the project on D: | **you** click "Create project", I guide |
| Build AirSim 1.8.1 plugin from source (`build.cmd`) and add it to the project | me |
| Add human models (see §11-D) in varied poses: standing, lying, waving, partly hidden under rocks | me, using UE editor Python scripts |
| Give each human a segmentation ID (used for ground-truth boxes and the infrared/thermal camera) | me |
| Enable weather (fog, dust) and time of day (sun position) control | me |
| `settings.json` templates for 1/3/5/7/10 drones, with GPS, IMU, barometer, magnetometer, distance sensor, LiDAR, RGB + segmentation + infrared cameras, and ClockSpeed for faster-than-real-time runs | me |
| Package the map to a standalone exe on D: for experiments | me |

**Done when:**
- The packaged exe runs.
- Python can spawn and move humans at random positions each episode, and change fog/light.
- RGB, segmentation and infrared images come back per drone.
- 10 drones fly at an acceptable frame rate on the laptop (measured; if not, the 10-drone run uses lower render settings, documented).

### WP-2 Audio pipeline: real DSP (≈6 days)

- **Signal synthesis:**
  - 4-mic square array, 10 cm, 16 kHz.
  - Human distress speech from a public speech corpus, propagated with distance attenuation and delay (pyroomacoustics free-field / ground reflection).
  - Propeller ego-noise: either synthesised blade-pass harmonics at 50–250 Hz tied to rotor speed, or real drone ego-noise recordings (DREGON dataset, §11-E).
  - Environmental noise scaled to **40–80 dB SPL**.
- **GHDSS:** frequency-domain implementation (geometric constraint + higher-order decorrelation, after Nakajima et al.) with the rotor positions as known noise directions.
- **MUSIC:** STFT covariance → eigen-decomposition → noise subspace → spatial spectrum over azimuth. Also report SRP-PHAT as a comparison.
- **VAD:** energy + spectral centroid in 300–3400 Hz (as in conference); `webrtcvad` as a comparison.
- **Measured outputs:** DoA error vs SNR, VAD precision/recall vs dB SPL, GHDSS suppression in dB, runtime per frame.

**Done when:**
- Unit tests pass on synthetic cases with known direction (error < 5° at high SNR).
- The pipeline runs in under a 50 ms step budget for 5 drones.
- No ground truth is used inside the pipeline.

### WP-3 Vision, thermal and fusion (≈7 days)

- **Real YOLO** on live AirSim frames: YOLOv3u (the paper's model) **and** YOLOv8n/s (to see which works best). FP16 on the GPU.
- **Ground truth for metrics:** automatic person boxes from the segmentation camera → real precision, recall, F1, mAP@0.5, mAP@0.5:0.95 and FPR.
- **Wiener deconvolution** with a motion PSF from the drone's velocity and exposure time. Measure mAP with vs without, at hover vs cruise.
- **Lucas-Kanade optical flow** (OpenCV) with ego-motion compensation, used as a region-of-interest mask for YOLO. Measure the false-positive reduction and the time saved.
- **Thermal:** infrared camera image + temperature model (body 37 °C vs ambient, attenuation by fog density) → blob detector with ΔT threshold. Union-of-evidence gate with YOLO/VAD.
- **EKF:** 6-state, run at 20 Hz.
  - UAV state from GPS + IMU.
  - Target position estimated from DoA bearings taken from several viewpoints / several drones (see §11-A).
  - Report RMS localisation error for each fusion variant against the true victim position.
- **SAR dataset benchmark:** VisDrone2021-DET and HERIDAL, zero-shot vs fine-tuned (30 epochs, 6 GB-safe batch size).

**Done when:**
- Every vision/thermal/EKF metric in the planned tables is produced by a script from logged frames.
- The fine-tuned weights are saved with their training logs.

### WP-4 Swarm intelligence: GNN-PPO, energy, comms, allocation (≈10 days)

- **Battery:** both the linear model (conference) and the Shepherd LiPo 4S 5000 mAh model with payload and hover power (journal). Switchable from config.
  - Fix the time scale so delegation can actually happen inside an episode (§11-F).
  - Check that the paper's power and flight-time numbers agree with each other.
- **Comms:** a Gilbert-Elliott channel with delay and loss. **All** inter-drone information (neighbour states, rescue broadcasts, task claims) goes through it.
- **Task allocation:** Algorithm 1 exactly as written (battery > 40%, ≤ 300 m, 2 nearest), decentralised: each drone decides from the messages it received.
- **GNN-PPO:**
  - Node features = [position, velocity, battery, rescue flag].
  - **3 GAT layers**, edges within 300 m, carried over the comms channel.
  - **MAPPO-style centralised critic** on the joint state (CTDE).
  - Real PPO: GAE, clip 0.2, entropy 0.01, minibatch epochs.
  - Reward exactly as in the paper: coverage gain, speed², rescue, collision.
- **The policy really controls navigation.** It outputs velocity and yaw for patrol/coverage. The rescue interrupt and the allocation stay as defined algorithms (as in the paper).
- **FastEnv:** a headless kinematic twin of the AirSim env (same API, same mission logic, same audio/battery/comms models) running ~100× faster. Used for most training, then fine-tune and evaluate in AirSim (§11-B).
- **Training run:** at least 3 seeds, logged learning curves, checkpoints, TensorBoard.

**Done when:**
- Weights change during training (test).
- The learning curve rises and is reproducible across seeds.
- The trained policy beats random actions and lawnmower coverage in FastEnv and in AirSim.

### WP-5 Baselines and ablations (≈4 days)

| Baselines (journal Table XIII + extras) | Ablations (journal Table XII) |
|---|---|
| Single UAV + A* coverage | Audio-only (no visual confirm) |
| Multi-UAV random patrol | Visual-only (no audio) |
| Lawnmower / star sweep (scripted, no learning) | No thermal / no optical flow |
| Vision-only swarm | No EKF (raw DoA) |
| Thermal-only swarm | No GNN (MLP-PPO, same budget) |
| Centralised swarm (ground controller, affected by comms loss) | No PPO (random actions) |
| Independent PPO (no communication) | No task allocation |

**Done when:** each one is a config file, runs through the same evaluator, and has a short test.

### WP-6 Hardware abstraction and PX4 SITL (≈4 days)

- The env uses `HardwareInterface`. Make the `AirSimBackend` the one in use.
- Implement `PX4Backend` with MAVSDK/pymavlink: arm, take off, velocity setpoints, telemetry.
- Run PX4 SITL in Ubuntu WSL2 (installed on D:) connected to AirSim. Validate with 1 drone (5 if the laptop handles it).
- Measure the MAVLink round-trip latency for the latency table.

**Done when:** the same policy code flies a drone through the PX4 backend in SITL, and the `--backend px4` switch is a config option.

### WP-7 Experiments and statistics (≈7–10 days, mostly machine time)

- **Protocol:**
  - **30 episodes per condition** (fixed, published seed list).
  - 3 training seeds for learned agents.
  - Pre-registered metric definitions (§6).
  - Evaluation uses frozen checkpoints only.
- **Sweeps:**
  - main results
  - baselines
  - ablations
  - swarm size 3/5/7/10
  - survivors 1/3/5/7
  - noise 40–80 dB SPL
  - lighting
  - fog/smoke visibility
  - sensor-noise injection
  - packet delay/loss
  - battery model linear vs Shepherd
  - YOLOv3 vs v8
- **Statistics:**
  - Shapiro-Wilk; Welch t-test or Mann-Whitney U as appropriate.
  - Wilcoxon only where pairs really share seeds.
  - **Holm correction** for multiple comparisons.
  - Effect sizes, bootstrap 95% CIs.
  - All computed with SciPy from the raw CSVs.
- **Latency:** per-stage profiler (CUDA-synchronised timers, 1000+ steps, warm-up discarded), reported on the real laptop GPU.
- **Outputs:** `results/<run_id>/` with config, git hash, seeds, per-step and per-episode logs, plus auto-generated LaTeX tables and PDF figures.

**Done when:** `scripts/make_tables` and `scripts/make_figures` rebuild every paper table/figure from raw logs with one command.

### WP-8 Documentation and paper support (≈3 days, plus writing)

- New honest README, setup guide (incl. Unreal/AirSim build), and an architecture doc.
- Reproducibility package: environment file, map build steps, seeds, a commands-to-results map.
- Paper support: a results summary, a "which configuration works best" analysis, a limitations list, and checked references (fix the [11] author/page mismatch and the swapped citations).

---

## 5. Schedule and milestones

Estimated ≈ 9–11 weeks part-time, assuming the Unreal install goes smoothly. Long runs happen overnight.

| Milestone | Contents | Week |
|---|---|---|
| **M0** Clean base | WP-0 merged; tests green; demo still runs | 1 |
| **M1** New world | WP-1 packaged map with humans, thermal IDs, weather, multi-drone settings | 2–3 |
| **M2** Real perception | WP-2 audio + WP-3 vision/thermal/EKF unit-tested and integrated | 3–5 |
| **M3** Learning swarm | WP-4 trained GNN-PPO beating scripted/random baselines | 5–7 |
| **M4** Comparators + hardware | WP-5 baselines/ablations, WP-6 PX4 SITL | 7–8 |
| **M5** Results frozen | WP-7 all sweeps run; tables/figures generated; stats done | 8–10 |
| **M6** Paper-ready | WP-8 docs, reproducibility package, results analysis | 10–11 |

WP-2 and WP-3 can be built in parallel with WP-1, because they can be tested on the current exe and on synthetic data.

---

## 6. Metric definitions (fixed before running experiments)

| Metric | Definition |
|---|---|
| Rescue success rate | Victims confirmed ÷ victims placed, per episode. Mean, std and 95% CI over episodes. |
| First-response time | Sim-seconds from the first VAD trigger on a victim to its confirmation |
| Time-to-all-rescued | Sim-seconds from episode start until the last victim is confirmed (or censored at timeout) |
| Coverage | % of map cells seen inside any drone camera footprint by episode end |
| Collision avoidance rate | 1 − (episodes with ≥1 collision ÷ episodes), plus collisions per 1000 drone-steps |
| Energy | Total Wh used. "Savings vs naive" is measured against an always-max-speed policy actually run. |
| Delegation events | Count per episode |
| DoA error | Absolute angle error vs true bearing, at each SNR |
| Localisation RMSE | Error of the estimated victim position sent to base, vs truth |
| Detection metrics | Precision, recall, F1, mAP@0.5, mAP@0.5:0.95, FPR against segmentation-camera ground truth |
| VAD precision/recall | Against known speech-present / speech-absent frames |
| Latency | Per-stage ms and end-to-end FPS on the RTX 3050 Laptop |

---

## 7. Quality and engineering practice

- **Branching:** `main` is always runnable; one branch per WP (`wp1-unreal-env`, …). Commit messages explain what changed and why.
- **Testing:**
  - Unit tests for DSP (known DoA), EKF (synthetic trajectories), battery (energy conservation), allocation (Algorithm 1 cases), comms (loss statistics), PPO (gradients flow, weights change).
  - Integration smoke test on FastEnv.
  - AirSim tests marked and skipped when the simulator isn't running.
- **Config:** every run is fully described by one YAML plus a seed, saved next to its results with the git commit hash.
- **No hidden ground truth:** a review checklist item for every perception/fusion module.
- **Code review:** I run `/code-review` on each WP before merging.

---

## 8. Risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| UE 4.27 / AirSim build fails on this machine | Medium | High | Pin AirSim 1.8.1 + VS 2022 v143 toolset (known-good combo). Fall back to Colosseum. |
| Landscape Mountains sample unavailable for 4.27 | Low–Med | High | Use the closest supported engine version, or rebuild a similar terrain from free landscape assets. |
| Laptop too slow for 10 drones + 3 cameras each | High | Medium | Lower render resolution/settings, cameras only when needed, ClockSpeed tuning. Report the actual settings. |
| C: disk full during VS/WSL install | High | Medium | Clean temp/caches first. Install WSL distro and UE on D:. |
| AirSim training too slow in real time | High | High | FastEnv for training, AirSim for fine-tune + evaluation. |
| COCO YOLO doesn't detect stylised human models well | Medium | High | Use realistic human models (§11-D). Fine-tune on auto-labelled AirSim frames (reported separately). |
| GNN-PPO doesn't beat strong scripted baselines | Medium | Medium | That is a valid finding. Report it honestly, tune reward/architecture within a fixed budget, and include the scripted sweep as a baseline. |
| Results much lower than old papers | High | Low (expected) | Agreed policy: report the real numbers. |

---

## 9. Changes to the old papers' method (to be reflected in the new paper)

| Old text | Change | Reason |
|---|---|---|
| Training with Ray RLlib, 4 workers | Own PyTorch MAPPO trainer + FastEnv | The RLlib path was broken and AirSim allows one client process per sim |
| EKF state = target, with GPS/IMU "measurements" of the target | EKF for UAV state + bearing-only target localiser | GPS/IMU measure the drone, not the victim (§11-A) |
| GPU latency on RTX 3080 | Measured on RTX 3050 Laptop | Actual hardware |
| Pixhawk 4 + Jetson HITL | PX4 SITL | No hardware available |
| Battery reaches 20% within 500 steps | Fixed time scale / initial SoC | Impossible with the stated formula |

---

## 10. Your actions (things only you can do)

1. Approve installs (Visual Studio Build Tools, Epic Launcher, WSL Ubuntu, CUDA PyTorch) as they come up.
2. Sign in to / create an **Epic Games account** and click "Install UE 4.27" + "Create project" for Landscape Mountains (I'll walk you through it).
3. If we use Mixamo characters: sign in to a free **Adobe account** and download the characters I list.
4. Approve dataset downloads (sizes listed in §11-E).
5. Let long experiment runs go overnight (laptop plugged in, sleep disabled).
6. Review each milestone.

---

## 11. Decisions

**Decided 2026-11-21:**
- **A:** correct EKF (per-drone GPS + IMU EKF, plus a bearing-only target localiser)
- **B:** FastEnv training, then AirSim fine-tune and evaluation
- **D:** Mixamo human models
- **E:** all four datasets approved for download to D:

**Still open:** C, F, G, H below.

The original options are kept below for the record.

**A. EKF formulation.** The journal fuses GPS and IMU *as if they measured the victim*, which is not physically right. Proposal: EKF for each drone's own state (GPS + IMU), plus a target localiser fusing DoA bearings from several positions/drones. This keeps the "GPS + IMU + MUSIC" story and makes it correct.

**B. Training approach.** Proposal: train mostly in **FastEnv** (fast headless twin), then fine-tune and evaluate in AirSim. Training only in AirSim would take weeks on this laptop.

**C. Detector.** Report YOLOv3u (as in the papers) **and** YOLOv8 and pick the best. Or YOLOv3 only?

**D. Human models.**
- **Mixamo** (free, realistic, many poses; needs a free Adobe account) — recommended.
- **UE4 Mannequin** (built in, but grey and stylised; YOLO will detect it worse).

**E. Downloads.**
- VisDrone2021-DET (~2 GB), HERIDAL (~3 GB)
- A speech corpus subset (~0.5 GB)
- DREGON drone ego-noise (~1 GB, optional)

Total under 7 GB, stored on D:. OK?

**F. Battery and episode length.** Proposal: episodes measured in sim-seconds (e.g. 15 min of mission time at ClockSpeed > 1) **and** random initial charge of 30–100%, so delegation actually happens and can be measured.

**G. Episodes per condition.** 30 (as in the journal), or 50 for tighter confidence intervals (≈1.7× machine time)?

**H. Git hosting.** The repo has no remote. Should I create a private GitHub repo for backups and history, or keep it local only?

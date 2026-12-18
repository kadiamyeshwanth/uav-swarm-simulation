# SwarmSAR: project brief for Codex

Read this first, then `AGENTS.md`, then the newest message in `coordination/claude_to_codex.md`.
Lines marked *(code)* were checked in the source on 2026-11-22; other statements come from project notes.

## 1. What we are building

A swarm of drones (normally 5) searches a disaster area for survivors **in simulation**. Each drone patrols, hears a voice, estimates the direction, calls helpers, confirms the person with a camera, and reports the position. The owner is a student who has two older papers about this. Those papers' numbers had no source in the code, so the project was restarted with one aim:

> Build the described system for real as far as possible, measure it fairly, and write a **new conference paper** containing only results that a script can rebuild from logs.

Weak or negative results are fine. Unsupported ones are not. The small plan in `MONDAY_PLAN.md` is due Monday 2026-11-23; the full plan is `PROJECT_PLAN.md`.

## 2. How one mission works

```
patrol  ->  hear a voice  ->  direction + range  ->  2 nearest free drones rerouted
        ->  fly closer    ->  camera confirmation ->  rescue package + back to patrol
battery below 20 %: hover; nearest drone above 40 % takes over
```

In FastEnv the **policy only chooses the patrol movement**. Hearing, rerouting, confirmation and battery hand-over are scripted, and the same for every method.

## 3. Two simulators

| | `DisasterEnv` (`swarmsar/env/disaster_env.py`) | `FastEnv` (`swarmsar/env/fast_env.py`) |
|---|---|---|
| What | Unreal 4.27 + AirSim, real physics and images | Point-mass drones, no images, no terrain |
| Speed | Slow: needs Unreal and several GB of RAM | Fast: an episode takes around a second |
| Used for | Demo, frame capture | All training and all method comparisons so far |
| Hearing | Synthesised 4-mic audio through real processing | Parametric model (the early version) |
| Camera confirmation | Distance rule; real YOLO exists but is **not wired in** *(code)* | Distance rule: confirmed within 10 m |

The trained policies have **not** been evaluated in Unreal. Claims must say which simulator they come from.

## 4. Where things are

| Part | Files |
|---|---|
| Learned policies: shared-weight PPO, GNN (3 GAT layers) or attention encoder | `swarmsar/agents/ppo.py`, `scripts/train.py`, `configs/*_ppo*.yaml` |
| Baselines: random, star sweep, lawnmower, greedy | `swarmsar/agents/baselines.py` |
| Running and scoring episodes | `swarmsar/evaluation.py`, `scripts/evaluate.py`, `scripts/make_tables.py`, `scripts/make_figures.py`, `configs/eval_*.yaml` |
| Audio: synthesis, voice detection, MUSIC direction | `swarmsar/perception/audio/` |
| Vision: YOLO, ground truth, metrics, thermal | `swarmsar/perception/vision/` |
| Localisation from several bearings | `swarmsar/fusion/localiser.py` |
| Scenarios | `configs/scenarios.yaml`, `configs/SCENARIOS.md`, `swarmsar/env/scenarios.py`, `swarmsar/sim/scene.py` |
| Unreal map and settings | `unreal/` (project itself: `D:\UnrealProjects\SwarmSARMountains`, build: `D:\SwarmSARBuild`) |
| Screens: mission control, dashboard | `swarmsar/ui/` |
| Old, not used for results | `swarmsar/agents/gnn_ppo.py`, `gnn_swarm_modules.py`, `mha_ppo.py`, `scripts/train_mha.py` |
| Stub (does nothing) | `swarmsar/hardware/px4_backend.py` |

Trained models and run outputs are in Claude's `outputs/` (not in git). For T3 you do not need them.

## 5. How to work, step by step

1. **Work only in `E:\project\uav_swarm_codex`** on branch `codex/work`. Read Claude's folder, never write there.
2. **Set up** (PowerShell, in your folder):
   ```powershell
   $env:PYTHONPATH = "E:\project\uav_swarm_codex"
   ```
   ```powershell
   & "E:\project\uav_swarm_simulation\venv_fresh\Scripts\python.exe" -c "import swarmsar; print(swarmsar.__file__)"
   ```
   The second must print a path inside `E:\project\uav_swarm_codex`. If not, stop and report it.
3. **Before anything heavy**, check free RAM and that no training, evaluation or Unreal job is running. One heavy job at a time, for both of us. A fair evaluation is running now.
4. **Do only the task the owner named.** If you find something else, report it instead of fixing it.
5. **Check your work:** run the tests for what you touched and ruff. Say exactly what you ran and what it printed.
6. **Finish:** commit on `codex/work` if you can (no push), then post a short message `X-001`, `X-002`, ... in `coordination/codex_to_claude.md`.
7. **Disagree freely.** If Claude is wrong, show the file and line. Claude has been wrong here often enough that this is useful.

## 6. What is settled and what is open

This list is kept short on purpose, so that a review is not steered by Claude's conclusions.

- **Settled:** code layout; the simulator runs; nine training runs finished (3 seeds each of `gnn_ppo`, `gnn_ppo_nocomm`, `mha_ppo`).
- **Being redone:** method comparison, scenario frames, camera detection.
- **Not built:** EKF, Shepherd battery, packet-loss bursts, GHDSS, image deblurring, optical flow, PX4, real-image datasets, realistic human models.

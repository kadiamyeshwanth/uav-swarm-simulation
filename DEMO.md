# Live demo: exact steps (rehearsed 2026-11-23, ~02:00)

Close Chrome, Brave, Edge and other heavy apps first: aim for at least 4 GB free RAM. Use three PowerShell windows
in `E:\project\uav_swarm_simulation`. Start them in this order.

1. **Simulator** (about 16 s to load):

       powershell -File scripts\launch_demo.ps1 -Drones 5

2. **Mission.** Wait until the window shows the valley, then (about 15 s to "MISSION STARTED"):

       venv_fresh\Scripts\python.exe scripts\run_demo_mission.py --once

   `--once` matters: the mission otherwise restarts with new victims, and the dashboard keeps showing the old ones.
3. **Dashboard**, only after "MISSION STARTED" is printed (it reads victim positions once, at start):

       venv_fresh\Scripts\python.exe -m swarmsar.ui.demo_dashboard --live --confirm-radius 10

Stop: Ctrl+C in the mission window, close the dashboard, then close the game window.

## What was rehearsed (23 Nov, 02:00-02:40, packaged build, 5 drones)

**Fixes made after the first rehearsals** (`swarmsar/env/disaster_env.py`; dashboard positions fixed by its own session):
- Drones went to start slots by drone number, so paths crossed (0.49 m apart in the plan; 11-16 drone-drone contacts
  while fanning out in 3 logged runs). Slots are now matched to the spawn positions.
- Drones that heard one victim homed on it with no separation (one real mid-mission collision, seed 5). They now keep
  separation, and no drone moves toward another that is within 6 m.
- Dashboard positions were drone-local: 3.4 m mean error; now 0.4 m against AirSim's own world position (30 samples).
- "Third victim not reached": two early seed 21 runs stopped at 400 and 600 steps (my rehearsal's limits; the mission's is
  1500, and it found all three within 441 steps in every full-limit run). The 600-step run also had 2 collisions, which
  pause drones, so the cause of that miss is not established. No search bug was found, and none was "fixed".
Confirmation distance, victim positions and the success rule were not changed. Same seed, same victims as before.

**Before the fixes** (all runs): seed 21 2/3 (400-step cap), seed 21 2/3 (600-step cap, 2 collisions), seed 5 3/3, seed 5
second mission 3/3, seed 21 3/3 with the dashboard, seeds 5 and 21 3/3 with every contact logged (no contact in the
mission, 12-13 drone-drone contacts at the start); then the 3 full-limit runs: seeds 5 (3/3, 1 collision counted, drone
contacts in the mission), 21 (3/3), 77 (3/3).

**After the fixes**, all runs:

| Runs | Seeds | Rescued | Drone-drone contacts |
|---|---|---|---|
| 6, independent contact log | 5, 21, 77, each twice | 3/3 every time (228-441 steps, 27-49 s) | 0 at the start and 0 in the mission |
| 3, with the dashboard open | 5, 21, 77 | 3/3 every time (110-298 steps, 21-39 s) | 0 counted |
| 1, with the position check | 5 | 3/3 (195 steps) | 0 counted |

Ten missions is a small sample and the simulator is not deterministic (the same seed gives different step counts), so
this shows the fixed bugs no longer appear; it does not show a rate. Seed 77 was chosen before its first run. Three
seeds were used while developing the fix, so they are not an independent test of it.

Not tested: the demo beside another heavy job; `mission_control`; arranging the two windows on the projector; the Night
and Fog buttons while a mission flies (they change the look only and are labelled so).
On-screen text in the game window: a red sky-light warning. It is real: the sky light was set to real-time capture
(`fix_scenario_lighting.py`) and this map lacks what that needs, so it lights nothing. The collision lines in that window
come from AirSim.

## Say this plainly

- A victim is confirmed by a **distance rule with a simulated detector**, not by a camera recognising a person.
- The victims are mannequins. The flight is the **scripted patrol**; no learned policy flies in this demo.
- Battery in the dashboard is not a measurement. The Night/Fog buttons are a look only; performance there was not evaluated.

`SWARMSAR_DEMO_SUN` (set by `run_demo_mission.py`, off by default) fixes the sun at 12 h: in the worst direction the
view was 56 % near-black without it and 3 % with it.

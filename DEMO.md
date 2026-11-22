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

## What was rehearsed, and what was not

- Seed 5 with the demo sun at 12 h: 3/3 victims, 0 collisions, 41 s; a second mission in the same run: 3/3, 0, 16 s.
  Seed 21 (not the demo default): 2/3 with 2 collisions in 600 steps. The default seed was chosen because it works,
  so present it as a demonstration, not as a success rate.
- The dashboard started, connected and stayed up for 75-90 s with no errors. Its window was not looked at by the
  session that rehearsed it, so check how it looks.
- Demo beside training was not tested. Training and evaluation had finished.
- `mission_control` was not rehearsed.

## Say this plainly

- A victim is confirmed by a **distance rule with a simulated detector**, not by a camera recognising a person.
- The victims are mannequins. The flight is the **scripted patrol**; no learned policy flies in this demo.
- The dashboard's drone positions are off by up to 4.2 m (AirSim reports each drone from its own spawn point; spawn
  spacing is 3 m). Battery in the dashboard is not a measurement.

`SWARMSAR_DEMO_SUN` (set by `run_demo_mission.py`, off by default) fixes the sun at 12 h: in the worst direction the
view was 56 % near-black without it and 3 % with it.

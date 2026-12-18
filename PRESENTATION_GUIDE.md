# Presentation guide: what to say, what to click (Monday evaluation)

Simple words. Say only what is true. Never say the trained AI beat the scripted method in the final test: it did not.

## Part A. The idea in 30 seconds
After an earthquake or flood, rescuers need to find people fast. One drone is slow. A **swarm** of drones can split the area and
share what they find. SwarmSAR is a simulator to test swarm search-and-rescue. We compared scripted methods (lawnmower sweep,
star sweep, greedy, random) with two learned AI methods (PPO with a GNN or an attention encoder).

## Part B. Slide by slide (22 slides)
| Slide | Say |
|---|---|
| 1 SwarmSAR | Title, names, one line on the goal: a drone swarm helping in disaster areas. |
| 2 The problem | Disasters, little time, rough terrain, victims shout for help. Drones can cover ground fast. |
| 3-8 Architecture 1-6 | Walk left to right: (1) whole system, (2) two simulators: FastEnv = fast point-mass model used for all training and comparisons; Unreal+AirSim = realistic 3D mountain demo, (3) drone loop: patrol, hear a call, call helpers, close in, confirm when within 10 m, (4) learning part: PPO with GNN or attention, (5) communication: drones only use messages they actually received, (6) evaluation pipeline: seeds, tuning vs test, paired tests. |
| 9 Methods | Four scripted baselines (tuned on separate seeds) and two PPO encoders. |
| 10 Protocol | Tuning seeds 5000-5029. Final test seeds 11000-11029, used once. Wilcoxon test with Holm correction. |
| 11-12 Legacy benchmark | First version had information leaks. Lawnmower wins at 3 drones, no clear difference at 5, PPO wins at 10. |
| 13 Honest reading | These legacy results are not the final claim. |
| 14 Audit | We found our own leaks and mistakes and fixed them. This is a strength. |
| 15 Received mode | Final, leak-free test: both PPO methods are slower than the tuned lawnmower (28 s vs about 200 s). Only 2 of 6 training runs learned. We report this as it is. |
| 16 Demonstration | Now go to the live demo (Part C). |
| 17-19 Videos | Backup clips of the same demo. Play if the live demo fails. |
| 20 Appendix | Commands, only if asked. |
| 21 Honest scope | Not done: trained policy inside Unreal, camera detection, fog/night/forest evaluation. These are future work. |
| 22 Take-away | A fair, honest testbed; the learned method did not beat a good scripted one yet; next steps listed. |

## Part C. Live demo, step by step (about 5 minutes)
Before the teacher arrives (10 min ahead): close Chrome and all heavy apps (need 4 GB free RAM). Open three PowerShell windows in
`E:\project\uav_swarm_simulation`. Keep the deck open on slide 16 and the videos as backup.

1. Window 1: `powershell -File scripts\launch_demo.ps1 -Drones 5 -SkyFix` (wait ~16 s for the valley).
2. Window 2: `venv_fresh\Scripts\python.exe scripts\run_demo_mission.py --once --wait-enter` (wait for "MISSION STARTED"; the drones hover).
3. Window 3: `venv_fresh\Scripts\python.exe -m swarmsar.ui.demo_dashboard --live --confirm-radius 10`. Check 5 drones and 3 red victims, then press Enter in window 2: the drones fly.
4. Say while it runs: "Five drones fly a star sweep from the start area. When a drone hears a victim's voice, it calls the nearest
   free drones. A victim counts as found when a drone is within 10 metres."
5. Show tabs in this order: **Live mission** (map, drones, victims found), **Drone cameras**, **FastEnv live** (our comparison
   simulator, same seed, GNN vs lawnmower vs star sweep), **Comparison**, **Final results** (the honest numbers).
6. Optional: press **Night**, then **Day**. Say "Visual mode only: it changes the look, not the results." Press **Fog last**
   (fog stays until you restart).
7. Stop: Ctrl+C in window 2, close the dashboard, close the game.

If it hangs or crashes: do not debug in front of the teacher. Say "the simulator is heavy on this laptop", close all, and play
slides 17-19 (recorded clips of the same run).

## Part D. Questions the teacher may ask (honest answers)
- **Did your AI work?** In the final fair test, no: it is slower than a tuned lawnmower. 2 of 6 training runs learned. Earlier, leaky
  tests looked better; we found the leaks and report both.
- **Why show a negative result?** Because the numbers come from logged runs on seeds fixed in advance.
- **Does the trained policy run in Unreal?** No. Unreal shows a scripted patrol. Training and comparison are in FastEnv.
- **Are victims detected by camera?** No. Confirmation is a distance rule (10 m) in simulation. Camera detection is future work.
- **Is night/fog tested?** Only as a visual mode. No results claimed.
- **What is new?** The controlled information flow (received-message mode), tuned baselines, closed test seeds, paired statistics.
- **Why not more training?** Time and a 6 GB laptop GPU; 1M steps per run. Longer training is future work.
- **Can a victim be missed in the demo?** Yes, sometimes. It is a rehearsal-level demo, not a result.

## Part E. Paper
`paper/SwarmSAR_overleaf.zip` -> upload to Overleaf, compile, check for errors. If the teacher asks for the paper, say it is in
IEEE conference format and the compile check is pending.

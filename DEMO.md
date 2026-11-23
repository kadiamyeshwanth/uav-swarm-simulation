# Live demo: exact steps (rehearsed 2026-11-23, ~02:00)

Close Chrome, Brave, Edge and other heavy apps first: aim for at least 4 GB free RAM. Use three PowerShell windows
in `E:\project\uav_swarm_simulation`. Start them in this order.

1. **Simulator** (about 16 s to load):

       powershell -File scripts\launch_demo.ps1 -Drones 5

   **Optional:** add `-SkyFix`. It removes the red sky-light warning and lights shadows slightly (see below). Same build;
   without it nothing changes, so leaving it out is the fallback.

2. **Mission.** Wait until the window shows the valley, then (about 15 s to "MISSION STARTED"):

       venv_fresh\Scripts\python.exe scripts\run_demo_mission.py --once --wait-enter

   `--once` matters: the mission otherwise restarts with new victims, and the dashboard keeps showing the old ones.
   `--wait-enter` makes the drones hover after "MISSION STARTED" until you press Enter in this window.
3. **Dashboard**, only after "MISSION STARTED" is printed (it reads victim positions once, at start):

       venv_fresh\Scripts\python.exe -m swarmsar.ui.demo_dashboard --live --confirm-radius 10

   Check that it shows the 5 drones and 3 red victims, **then press Enter in the mission window**. The drones fly.

   The dashboard's victim count is its own distance-rule count since it started; the mission log is the authoritative
   result. Without the wait (23 Nov 04:05, seed 5) the dashboard said 2/3 while the mission rescued 3/3: the victim 24 m
   from the start was confirmed before the dashboard was running. With the wait (23 Nov 09:39, seed 5, Enter pressed 20 s
   after the dashboard was started; tried once): mission 3/3, 0 collisions, 266 steps; dashboard 3/3, all three confirmations in
   its log.

4. **Optional looks** (buttons at the bottom of "Live mission"; pictures in "Drone cameras"). Use this order:
   1. Show the normal flight with **RGB** first.
   2. **Night** (changes the camera view to RGB | simulated thermal by itself). **Day** brings daylight back.
   3. **Thermal** / **Both** in "Drone cameras", if wanted.
   4. **Fog last.** Day, Night and Reset do not remove the fog. To get rid of it, close the dashboard, start the mission
      again (step 2, then step 3).
   A mission that starts sets the sun back to 12 h.

**Restart button.** Start the mission with `--once --wait-enter --restart-button` instead. After a mission ends it waits.
Pressing the red **Restart mission** button (right end of the Scenario strip) and then **OK** stops the current mission, or
the waiting script, and starts again. The dashboard clears its counts, trails and confirmations table and logs
"Mission restarted (run N, seed 5): counts cleared". AirSim reset puts the drones back on the ground; they take off with the same seed, so the victims are where
they were in run 1. They hover 2 s, then fly; no Enter is needed after a restart. The mission side is
`swarmsar/demo_control.py` (a request file in `outputs/demo_control`). Without the dashboard button, the same request is:

    venv_fresh\Scripts\python.exe -c "from swarmsar import demo_control as d; d.request_restart()"

Rehearsed 23 Nov ~10:00 (seed 5, `-SkyFix`, button clicked in the real window, tried once each):

| Step | Mission | Dashboard |
|---|---|---|
| Run 1, Restart pressed mid-mission | stopped at 2/3, 0 collisions | 2/3, then 0/3 with all victims red, trails and confirmations table empty |
| Run 2 | 3/3, 0 collisions, 164 steps | 3/3; table lists only run 2's three confirmations |
| Restart pressed while waiting after the end; run 3 | 3/3, 0 collisions, 198 steps | reset again, 3/3 |

Seen: the event log shows "Collision: DroneN" lines just before "Mission restarted": the drones touch the ground in the reset,
before the dashboard clears its count; the collision count after the restart is 0. A reset takes 10-20 s. Three quick clicks
from my automation tool did not open the dialog; a slower press did. A normal mouse click is expected to work, but this
was not tested by hand. After a mission ends, the dashboard's mission time keeps running.

Stop: Ctrl+C in the mission window, close the dashboard, then close the game window.

**Record a video (Windows Game Bar, installed; recording itself was NOT tested, check one short clip first):**
1. Click the window to record (the game, or the dashboard) so it is in front.
2. **Win+Alt+R** starts recording; a small timer appears. Win+G opens Game Bar if nothing happens (allow the app as a
   "game" there if asked).
3. **Win+Alt+R** again stops. The file is saved in the Captures folder inside your Videos folder.
Game Bar records **one window only**: record the game and the dashboard in two runs, one mission each. It does not
record the desktop. Mute the microphone with Win+Alt+M if it is on. OBS is not installed.

**If something hangs:** if the game closes or crashes, the mission window **hangs without an error** (still hung more than
2 minutes later) and does not recover when the game is started again. The dashboard stays open but freezes on the last
numbers, still shows "LIVE AIRSIM", and prints "telemetry error: Request timed out". Close all three, then start again
from step 1. (If Ctrl+C does nothing in the mission window, close that window.)

## What was rehearsed (23 Nov, 02:00-02:40, packaged build, 5 drones)

**Fixes made after the first rehearsals** (`swarmsar/env/disaster_env.py`; dashboard positions fixed by its own session):
- Drones went to start slots by drone number, so paths crossed (0.49 m apart in the plan; 11-16 drone-drone contacts
  while fanning out in 3 logged runs). Slots are now matched to the spawn positions.
- Drones that heard one victim homed on it with no separation (one real mid-mission collision, seed 5). They now keep
  separation, and no drone moves toward another that is within 6 m.
- Dashboard positions were drone-local: 3.4 m mean error; now 0.4 m against AirSim's own world position (30 samples).
- "Third victim not reached": two early seed 21 runs stopped at 400 and 600 steps (my rehearsal's limits; the mission's is
  1500). The 600-step run also had 2 collisions, which pause drones, so the cause of that miss is not established. A later
  run did miss a victim at the full limit (see "Not fixed" below).
Confirmation distance, victim positions and the success rule were not changed. Same seed, same victims as before.

**Before the fixes** (all runs): seed 21 2/3 (400-step cap), seed 21 2/3 (600-step cap, 2 collisions), seed 5 3/3, seed 5
second mission 3/3, seed 21 3/3 with the dashboard, seeds 5 and 21 3/3 with every contact logged (no contact in the
mission, 12-13 drone-drone contacts at the start); then the 3 full-limit runs: seeds 5 (3/3, 1 collision counted, drone
contacts in the mission), 21 (3/3), 77 (3/3).

**After the first fixes**, ten runs (later shown to be lucky: see "third fix" below):

| Runs | Seeds | Rescued | Drone-drone contacts |
|---|---|---|---|
| 6, independent contact log | 5, 21, 77, each twice | 3/3 every time (228-441 steps, 27-49 s) | 0 at the start and 0 in the mission |
| 3, with the dashboard open | 5, 21, 77 | 3/3 every time (110-298 steps, 21-39 s) | 0 counted |
| 1, with the position check | 5 | 3/3 (195 steps) | 0 counted |

Ten missions is a small sample and the simulator is not deterministic (the same seed gives different step counts), so
these ten runs do not show a rate; the closing-speed problem was still there. Seed 77 was chosen before its first run. Three
seeds were used while developing the fix, so they are not an independent test of it.

**Looks and failure test** (23 Nov, 02:36-02:57; `configs/scenarios.yaml` hours 12 and 23, fog parameter 0.218):

| Check | Result |
|---|---|
| Nine more missions during these checks (seed 21 loop x4, seed 5, seed 77 x4) | 3/3 each, 0 collisions counted |
| Day / Night / Fog / Reset and RGB / Thermal / Both pressed in the real dashboard window | no errors, no callback exceptions (4 windows, 3 ran to the end; the first was cut off by my own time limit) |
| Dashboard speed | 2 of 2 runs with a stall watch: no pause over 1.5 s. In the 2 runs where I also took window screenshots, one stalled for about 55 s and the other was cut off (probably the same). That points to my screenshot tool; not proven |
| Night, started from a clear scene | mean brightness 0-1: a nearly black picture (day, same drones standing still: 52-56) |
| Night, after Fog | NOT dark: 23-91, because the fog stays |
| Fog | pale, nearly white pictures (120-165) with **straight visible edges**: the fog is a box, not a layer over the map |
| Fog switched off | only slowly: 168 to 122 in 30 s, about 150 to 132 over some minutes; three ways of switching it off and hiding particles did not help. A mission restart cleared it (33-57 after 8 s; tried once) |
| Thermal | small bright spots only where mannequins are in view, rest black (see limits) |
| Simulator killed in mid-mission, dashboard open | dashboard survives and reports "Request timed out" (last numbers stay, badge still says LIVE); mission hangs silently; neither recovered within a minute of a simulator restart |

**Sky light (`-SkyFix`, 23 Nov 02:58-03:10).** Not a repackage: only 1.5-1.8 GB RAM was free and an editor
out-of-memory crash had killed training once, so the engine setting (`r.SkyLight.RealTimeReflectionCapture=0`) is
passed at launch to the unchanged build. Changing the same setting in the map should give the same light through the same
engine path; that was reasoned from engine settings, not tested. Same drones, default and `-SkyFix` runs:

| | Default | `-SkyFix` |
|---|---|---|
| Red warning in the game window | yes | none |
| Day, drones on the ground, near-black share of lower half (5 drones) | 7-21 % | 5-17 % |
| Day, hovering after the mission, mean brightness | 52-57 | 60-68 (drones were not in identical places) |
| Night, hovering, mean brightness | 0 | 2 (still black) |
| Rehearsal, seed 5 with the dashboard, one each | 3/3, **2 collisions counted**, 311 steps | 3/3, 0 collisions, 246 steps |

**The light is only a little better; the visible gain is that the warning is gone.** One run per setting cannot say that
either affects flying.

**Drone collisions, third fix (23 Nov 03:20-03:57).** That default run had a Drone1-Drone2 contact, so the "0 contacts"
of the earlier rehearsals was luck. Logging every step showed drones often passing within 0.1-3 m of each other.
- Cause, from the logs: the 6 m rule began far too late. Drones closing at 5-12 m/s need 4-6 m and more to stop, and they
  follow a velocity command slowly (about (command - speed)/5 s, 54 000 logged steps), so a zero command does not stop one.
- Fix (`_no_closing`): speed toward a drone within 35 m is limited to what can be shed in time, a drone above that limit
  gets a reverse command, and braking drones step to their right. Applies to patrol, reroute and audio lock. No victim,
  confirmation distance or success rule changed.
- Written before the runs: 12 missions (seeds 5 x6, 21 x2, 77 x2, 31, 58) pass only if 0 collisions and no pair ever
  closer than 2 m. Every attempt is listed:

| Rule | Missions | Missions with a counted collision | Closest pair in any mission | Rescued |
|---|---|---|---|---|
| Old 6 m rule (seed 5 x6) | 6 | 1 (4 counted) | 0.1 m | 3/3 in 5, **2/3 in one (1500 steps)** |
| First new version (zero command, linear limit) | 12 | 1 (2 counted): **failed the rule** | 1.2 m | 3/3 in all |
| Final version (measured lag, 35 m) | 12 | 0: passed | 5.7 m | 3/3 in all (45-283 steps, 13-52 s) |
| Final, independent contact log (seeds 5, 21) | 2 | 0 drone contacts in the mission or at start (ground touches only) | not logged | 3/3 |
| Final, exact steps of this file with `-SkyFix` and dashboard (seed 5) | 1 | 0 | not logged | 3/3, 224 steps |

A 12-mission attempt with a version that braked at any distance was stopped after no mission and rerun with the 35 m range.
Seeds 5, 21 and 77 were used while fixing; 31 and 58 were new when the rule was written but were flown with each version.
The pair distance is checked at each step (3 to 7 per second), so a closer pass between two steps is possible. 15 missions
is still a small sample.

**Not fixed: a mission can miss a victim.** One of the 6 old-rule missions (seed 5) ended 2/3: nobody came within 102 m of
victim 3 in 1500 steps. At the end all five drones were following reroute targets from audio locks (I think false ones;
not proven). It did not happen in the 15 runs with the final rule, but the search logic was not changed.

Black sky light: the night picture is black because nothing but the (below-horizon) sun lights the scene; the sky light
gives no light in day either. It breaks neither button, but night here means "no light at all", and day is darker
than it should be.

Not tested: the demo beside another heavy job; `mission_control`; arranging the two windows on the projector; a button
pressed at the same moment as a mission reset.
On-screen text in the game window: a red sky-light warning. It is real: the sky light was set to real-time capture
(`fix_scenario_lighting.py`) and this map lacks what that needs, so it lights nothing. The collision lines in that window
come from AirSim.

## Say this plainly

- A victim is confirmed by a **distance rule with a simulated detector**, not by a camera recognising a person.
- The victims are mannequins. The flight is the **scripted patrol**; no learned policy flies in this demo.
- Battery in the dashboard is not a measurement. The Night/Fog buttons are a look only; performance there was not evaluated. The fog
  number is uncalibrated (not a visibility in metres) and the mission does not use any camera.
- "Thermal" is simulated from object labels, not temperature. In this demo path objects without a label do not block it,
  so it sees mannequins **through trees and terrain**. Do not present it as evidence that thermal finds people.

`SWARMSAR_DEMO_SUN` (set by `run_demo_mission.py`, off by default) fixes the sun at 12 h: in the worst direction the
view was 56 % near-black without it and 3 % with it.

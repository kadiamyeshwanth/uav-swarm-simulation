"""Fly the live demo mission in the running packaged build (start it with scripts/launch_demo.ps1).

    venv_fresh\\Scripts\\python.exe scripts\\run_demo_mission.py            (seed 5, loops until Ctrl+C)

The built-in scripted patrol flies; no learned policy is involved. A victim is confirmed by a distance
rule with a simulated detector (not by a camera recognising a person) and the victims are mannequins.
Say so when showing it. The dashboard is display only: start it AFTER "MISSION STARTED" is printed,
because it reads the victim positions once, when it starts.

Restart button: the dashboard's Restart button writes a request file (swarmsar.demo_control). The mission
then stops, resets AirSim (drones back on the ground) and starts again with the first run's seed, so the
victims are where they were in run 1. With --restart-button the script also waits for that button after a
mission ends, instead of stopping or flying a new one.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RESTART_SETTLE_S = 2.0   # hover after a restart so the dashboard can clear its counts before the drones leave


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--sun", default="12", help="sun hour for the demo (empty string: the map's own light)")
    ap.add_argument("--steps", type=int, default=0, help="stop a mission after this many steps (0: the mission's own limit, 1500)")
    ap.add_argument("--once", action="store_true", help="fly one mission and stop")
    ap.add_argument("--wait-enter", action="store_true",
                    help="after the first MISSION STARTED, hover until Enter is pressed (start the dashboard first, "
                         "so it sees every confirmation)")
    ap.add_argument("--restart-button", action="store_true",
                    help="after a mission ends, wait for the dashboard's Restart button (Ctrl+C to stop)")
    a = ap.parse_args()
    if a.sun:
        os.environ["SWARMSAR_DEMO_SUN"] = a.sun
    import numpy as np

    from swarmsar import demo_control
    from swarmsar.env.disaster_env import DisasterEnv

    demo_control.take_restart_request()   # drop a stale request from an earlier session
    env = DisasterEnv(seed=a.seed)
    run, restart = 0, False
    while True:
        run += 1
        if restart:
            env.rng = np.random.default_rng(a.seed)   # same draws as run 1: same victims, same patrol headings
        env.reset()
        demo_control.take_restart_request()   # a second click during the reset must not restart again
        demo_control.write_mission(run, a.seed, env.victims)
        print(f"MISSION STARTED (run {run}, seed {a.seed}{', restarted' if restart else ''}), victims at "
              f"{[(round(x), round(y)) for x, y in env.victims]}", flush=True)
        if a.wait_enter and run == 1:
            input("Drones hover. Start the dashboard, check it shows 5 drones and 3 red victims, "
                  "then press Enter here to fly... ")
            print("FLYING", flush=True)
        elif restart:
            time.sleep(RESTART_SETTLE_S)
        restart = False
        t, n, done = time.time(), 0, False
        while n < (a.steps or env.max_steps) and not done:
            if demo_control.take_restart_request():
                restart = True
                break
            _, _, dones, _ = env.step({d: np.zeros(3) for d in env.drone_ids})
            n += 1
            done = bool(dones.get("__all__"))
        print(f"MISSION {'STOPPED for restart' if restart else 'ENDED'}: rescued {len(env.rescued_indices)}/"
              f"{len(env.victims)}, collisions {sum(env.collision_count.values())}, {n} steps, "
              f"{time.time() - t:.0f} s", flush=True)
        if restart:
            continue
        if a.restart_button:
            print("Waiting for the dashboard's Restart button (Ctrl+C to stop)...", flush=True)
            while not demo_control.take_restart_request():
                time.sleep(0.3)
            restart = True
            continue
        if a.once:
            break
        time.sleep(3.0)


if __name__ == "__main__":
    main()

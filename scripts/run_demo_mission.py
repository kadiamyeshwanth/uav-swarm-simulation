"""Fly the live demo mission in the running packaged build (start it with scripts/launch_demo.ps1).

    venv_fresh\\Scripts\\python.exe scripts\\run_demo_mission.py            (seed 5, loops until Ctrl+C)

The built-in scripted patrol flies; no learned policy is involved. A victim is confirmed by a distance
rule with a simulated detector (not by a camera recognising a person) and the victims are mannequins.
Say so when showing it. The dashboard is display only: start it AFTER "MISSION STARTED" is printed,
because it reads the victim positions once, when it starts.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--sun", default="12", help="sun hour for the demo (empty string: the map's own light)")
    ap.add_argument("--steps", type=int, default=0, help="stop a mission after this many steps (0: the mission's own limit, 1500)")
    ap.add_argument("--once", action="store_true", help="fly one mission and stop")
    ap.add_argument("--wait-enter", action="store_true",
                    help="after MISSION STARTED, hover until Enter is pressed (start the dashboard first, "
                         "so it sees every confirmation)")
    a = ap.parse_args()
    if a.sun:
        os.environ["SWARMSAR_DEMO_SUN"] = a.sun
    import numpy as np

    from swarmsar.env.disaster_env import DisasterEnv

    env = DisasterEnv(seed=a.seed)
    run = 0
    while True:
        run += 1
        env.reset()
        print(f"MISSION STARTED (run {run}, seed {a.seed}), victims at "
              f"{[(round(x), round(y)) for x, y in env.victims]}", flush=True)
        if a.wait_enter:
            input("Drones hover. Start the dashboard, check it shows 5 drones and 3 red victims, "
                  "then press Enter here to fly... ")
            print("FLYING", flush=True)
        t, n, done = time.time(), 0, False
        while n < (a.steps or env.max_steps) and not done:
            _, _, dones, _ = env.step({d: np.zeros(3) for d in env.drone_ids})
            n += 1
            done = bool(dones.get("__all__"))
        print(f"MISSION ENDED: rescued {len(env.rescued_indices)}/{len(env.victims)}, "
              f"collisions {sum(env.collision_count.values())}, {n} steps, {time.time() - t:.0f} s", flush=True)
        if a.once:
            break
        time.sleep(3.0)


if __name__ == "__main__":
    main()

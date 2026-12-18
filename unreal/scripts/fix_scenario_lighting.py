"""Make night and fire work in /Game/SwarmSAR/Maps/SwarmSAR_Mountain (UE 4.27 editor Python).

Measured problems (packaged build, 2026-11-22):
  * simSetTimeOfDay had no effect (mean frame luminance identical at 12, 18, 20, 23 and 02 h):
    the Landscapes Pack sun is not Movable, so AirSim cannot rotate it.
  * StarterContent P_Fire is ~1 m tall and disappears in the knee-high grass from the air.

Fix: DirectionalLight and SkyLight -> Movable, SkyLight real-time capture on (ambient light
follows the sun, so night is actually dark); scale the pooled fire/smoke emitters x5.

Run inside the editor:  UE4Editor.exe <uproject> -ExecCmds="py <this file>"
"""
import builtins
import os

import unreal

MAP = "/Game/SwarmSAR/Maps/SwarmSAR_Mountain"
FIRE_SCALE = 5.0
LOG_OUT = os.environ.get("SWARMSAR_BUILD_LOG", os.path.join(os.path.dirname(__file__), "fix_scenario_lighting.log"))
_log = open(LOG_OUT, "a", encoding="utf-8")


def log(*args):
    builtins.print(*args, file=_log, flush=True)
    unreal.log(" ".join(str(a) for a in args))


def main():
    unreal.AssetRegistryHelpers.get_asset_registry().wait_for_completion()
    unreal.EditorLoadingAndSavingUtils.load_map(MAP)
    world = unreal.EditorLevelLibrary.get_editor_world()
    n_light = n_sky = n_fx = 0
    for a in unreal.EditorLevelLibrary.get_all_level_actors():
        if isinstance(a, unreal.DirectionalLight):
            a.get_editor_property("root_component").set_mobility(unreal.ComponentMobility.MOVABLE)
            n_light += 1
        elif isinstance(a, unreal.SkyLight):
            comp = a.get_editor_property("light_component")
            comp.set_mobility(unreal.ComponentMobility.MOVABLE)
            try:
                comp.set_editor_property("real_time_capture", True)
            except Exception as exc:  # property name differs between engine versions
                log("SkyLight real_time_capture not set:", exc)
            n_sky += 1
        elif a.get_actor_label().startswith(("ScenarioFire_", "ScenarioSmoke_")):
            a.set_actor_scale3d(unreal.Vector(FIRE_SCALE, FIRE_SCALE, FIRE_SCALE))
            n_fx += 1
    log("MOVABLE directional", n_light, "skylight", n_sky, "| scaled emitters", n_fx)
    log("SAVED", unreal.EditorLoadingAndSavingUtils.save_map(world, MAP))
    log("FIX DONE")


try:
    main()
except Exception as exc:
    import traceback
    log("FIX FAILED", exc)
    log(traceback.format_exc())
    raise

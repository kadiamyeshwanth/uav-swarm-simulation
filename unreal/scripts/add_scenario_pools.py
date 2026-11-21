"""Add disaster-scenario actor pools to /Game/SwarmSAR/Maps/SwarmSAR_Mountain (UE 4.27 editor Python).

AirSim cannot create particle systems at runtime, and runtime mesh spawning depends on
asset lookup in the packaged build. So every scenario prop is placed here once, parked
far outside the search area, and ``swarmsar.sim.scene.SceneController.apply_scenario``
moves the ones it needs into place with ``simSetObjectPose``:

  ScenarioTree_00..39   Scots pines (Movable) for forest canopy over victims
  ScenarioFire_00..07   Emitter with StarterContent P_Fire
  ScenarioSmoke_00..07  Emitter with StarterContent P_Smoke
  ScenarioHotSpot_00..09  flat dark disc (burnt ground); gets a "hot" segmentation ID

Run inside the editor:  UE4Editor.exe <uproject> -ExecCmds="py <this file>"
"""
import builtins
import os

import unreal

MAP = "/Game/SwarmSAR/Maps/SwarmSAR_Mountain"
PARK = unreal.Vector(-350000.0, -350000.0, 50000.0)  # far corner of the landscape, 500 m up (below-ground spawns are rejected)
TREES = ["/Game/KiteDemo/Environments/Trees/ScotsPine_01/ScotsPine_01",
         "/Game/KiteDemo/Environments/Trees/ScotsPineTall_01/ScotsPineTall_01"]
FIRE = "/Game/StarterContent/Particles/P_Fire"
SMOKE = "/Game/StarterContent/Particles/P_Smoke"
DISC = "/Engine/BasicShapes/Cylinder"
DISC_MATERIAL = "/Game/StarterContent/Materials/M_Ground_Gravel"
N_TREES, N_FIRE, N_SMOKE, N_HOT = 40, 8, 8, 10

LOG_OUT = os.environ.get("SWARMSAR_BUILD_LOG", os.path.join(os.path.dirname(__file__), "add_scenario_pools.log"))
_log = open(LOG_OUT, "a", encoding="utf-8")


def log(*args):
    builtins.print(*args, file=_log, flush=True)
    unreal.log(" ".join(str(a) for a in args))


def movable(actor):
    root = actor.get_editor_property("root_component")
    if root is not None:
        root.set_mobility(unreal.ComponentMobility.MOVABLE)


def place(actor, label):
    if actor is None:
        raise RuntimeError(f"spawn failed for {label}")
    actor.set_actor_label(label)
    actor.set_folder_path("SwarmSAR/ScenarioPool")
    movable(actor)
    actor.set_actor_location(PARK, False, True)  # spawning directly at PARK is rejected
    return actor


def load(path):
    """Load an asset by package path. At editor startup (-ExecCmds) the asset registry
    may still be scanning, so wait for it and use the full object path."""
    name = path.rsplit("/", 1)[-1]
    obj = unreal.load_asset(f"{path}.{name}")
    if obj is None:
        obj = unreal.EditorAssetLibrary.load_asset(path)
    if obj is None:
        raise RuntimeError(f"could not load {path}")
    return obj


def main():
    unreal.AssetRegistryHelpers.get_asset_registry().wait_for_completion()
    unreal.EditorLoadingAndSavingUtils.load_map(MAP)
    world = unreal.EditorLevelLibrary.get_editor_world()
    for a in unreal.EditorLevelLibrary.get_all_level_actors():
        if a.get_actor_label().startswith("Scenario"):
            unreal.EditorLevelLibrary.destroy_actor(a)
    ps_actor = [a for a in unreal.EditorLevelLibrary.get_all_level_actors() if isinstance(a, unreal.PlayerStart)][0]
    spawn_at = ps_actor.get_actor_location() + unreal.Vector(0.0, 0.0, 20000.0)  # 200 m above the base

    rot = unreal.Rotator(0, 0, 0)
    for i in range(N_TREES):
        mesh = load(TREES[i % len(TREES)])
        place(unreal.EditorLevelLibrary.spawn_actor_from_object(mesh, spawn_at, rot), f"ScenarioTree_{i:02d}")

    for name, path, n in (("Fire", FIRE, N_FIRE), ("Smoke", SMOKE, N_SMOKE)):
        ps = load(path)
        for i in range(n):
            em = unreal.EditorLevelLibrary.spawn_actor_from_class(unreal.Emitter, spawn_at, rot)
            em.set_template(ps)
            place(em, f"Scenario{name}_{i:02d}")

    disc = load(DISC)
    mat = load(DISC_MATERIAL)
    for i in range(N_HOT):
        a = unreal.EditorLevelLibrary.spawn_actor_from_object(disc, spawn_at, rot)
        a.set_actor_scale3d(unreal.Vector(3.0, 3.0, 0.05))   # 3 m disc, 5 cm thick
        if mat is not None:
            a.static_mesh_component.set_material(0, mat)
        place(a, f"ScenarioHotSpot_{i:02d}")

    labels = sorted(a.get_actor_label() for a in unreal.EditorLevelLibrary.get_all_level_actors()
                    if a.get_actor_label().startswith("Scenario"))
    log("POOL", len(labels), labels[:3], "...", labels[-3:])
    sample = [a for a in unreal.EditorLevelLibrary.get_all_level_actors() if a.get_actor_label() == "ScenarioTree_00"]
    log("PARKED AT", sample[0].get_actor_location() if sample else None)
    log("SAVED", unreal.EditorLoadingAndSavingUtils.save_map(world, MAP))
    log("POOL DONE")


try:
    main()
except Exception as exc:
    import traceback
    log("POOL FAILED", exc)
    log(traceback.format_exc())
    raise

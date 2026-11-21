"""Add victim figures to /Game/SwarmSAR/Maps/SwarmSAR_Mountain (UE 4.27 editor Python).

Places NUM_VICTIMS UE mannequins (copied from the engine's Third-Person template into
/Game/Mannequin) as SkeletalMeshActors: about half standing (idle animation), half lying
on the ground. They are the only SkeletalMeshActors in the map, so the Python side finds
them with ``client.simListSceneObjects("SkeletalMeshActor.*")``, moves them to random
ground positions each episode with ``simSetObjectPose`` and tags them for segmentation
with ``simSetSegmentationObjectID``.

Run inside the editor:  UE4Editor.exe <uproject> -ExecCmds="py <this file>"
"""
import builtins
import json
import math
import os
import random

import unreal

MAP = "/Game/SwarmSAR/Maps/SwarmSAR_Mountain"
MESH = "/Game/Mannequin/Character/Mesh/SK_Mannequin"
IDLE = "/Game/Mannequin/Animations/ThirdPersonIdle"
NUM_VICTIMS = 10
SEED = 7

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
META = os.path.join(REPO, "unreal", "maps", "swarmsar_mountain_meta.json")
LOG_OUT = os.environ.get("SWARMSAR_BUILD_LOG", os.path.join(os.path.dirname(__file__), "add_victims.log"))
_log = open(LOG_OUT, "a", encoding="utf-8")


def log(*args):
    builtins.print(*args, file=_log, flush=True)
    unreal.log(" ".join(str(a) for a in args))


def main():
    rng = random.Random(SEED)
    unreal.EditorLoadingAndSavingUtils.load_map(MAP)
    world = unreal.EditorLevelLibrary.get_editor_world()
    meta = json.load(open(META, encoding="utf-8"))
    bx, by, bz = meta["base_ue_cm"]

    for a in unreal.EditorLevelLibrary.get_all_level_actors():
        if isinstance(a, unreal.SkeletalMeshActor):
            unreal.EditorLevelLibrary.destroy_actor(a)

    mesh = unreal.EditorAssetLibrary.load_asset(MESH)
    idle = unreal.EditorAssetLibrary.load_asset(IDLE)
    placed = []
    for i in range(NUM_VICTIMS):
        # initial spot: ring 40-150 m around the base (Python re-places them every episode)
        r, th = rng.uniform(4000, 15000), rng.uniform(0, 2 * math.pi)
        x, y = bx + r * math.cos(th), by + r * math.sin(th)
        hit = unreal.SystemLibrary.line_trace_single(
            world, unreal.Vector(x, y, 500000.0), unreal.Vector(x, y, -500000.0),
            unreal.TraceTypeQuery.TRACE_TYPE_QUERY1, False, [], unreal.DrawDebugTrace.NONE, True)
        z = hit.to_tuple()[4].z if hit is not None else bz
        lying = i % 2 == 1
        rot = unreal.Rotator(90.0, 0.0, rng.uniform(0, 360)) if lying else unreal.Rotator(0.0, 0.0, rng.uniform(0, 360))
        actor = unreal.EditorLevelLibrary.spawn_actor_from_class(
            unreal.SkeletalMeshActor, unreal.Vector(x, y, z + (15.0 if lying else 0.0)), rot)
        comp = actor.skeletal_mesh_component
        comp.set_skeletal_mesh(mesh)
        if not lying:
            comp.override_animation_data(idle, True, True, rng.uniform(0, 1), 1.0)
        actor.set_actor_label(f"Victim_{i:02d}_{'lying' if lying else 'standing'}")
        actor.set_folder_path("SwarmSAR/Victims")
        actor.tags = ["Victim"]
        placed.append(actor.get_name())
    log("VICTIMS", placed)
    log("SAVED", unreal.EditorLoadingAndSavingUtils.save_map(world, MAP))
    log("VICTIMS DONE")


try:
    main()
except Exception as exc:
    import traceback
    log("VICTIMS FAILED", exc)
    log(traceback.format_exc())
    raise

"""Inspect a Landscapes Pack map from the UE 4.27 editor (run as a Python commandlet).

    UE4Editor-Cmd.exe SwarmSARMountains.uproject -run=pythonscript -script="<this file>"

Prints the landscape bounds, existing actors by class, tree/rock meshes from
the Open World Demo Collection, and a coarse terrain-height grid around the origin.
"""
import builtins
import collections
import os

import unreal

MAP = "/Game/LandscapePackOne/Maps/Mountain_01"
OUT = os.environ.get("SWARMSAR_INSPECT_OUT", os.path.join(os.path.dirname(__file__), "inspect_map.txt"))
_out = open(OUT, "w", encoding="utf-8")


def print(*args):  # noqa: A001  commandlet stdout is not captured, so write to a file
    builtins.print(*args, file=_out, flush=True)

unreal.EditorLoadingAndSavingUtils.load_map(MAP)
world = unreal.EditorLevelLibrary.get_editor_world()
actors = unreal.EditorLevelLibrary.get_all_level_actors()

counts = collections.Counter(a.get_class().get_name() for a in actors)
print("ACTORS:", dict(counts.most_common(25)))

for a in actors:
    if isinstance(a, unreal.Landscape) or a.get_class().get_name().startswith("Landscape"):
        origin, extent = a.get_actor_bounds(False)
        print("LANDSCAPE", a.get_name(), "origin", origin, "extent", extent,
              "scale", a.get_actor_scale3d())
    if a.get_class().get_name() in ("PlayerStart", "DirectionalLight", "SkyLight",
                                     "ExponentialHeightFog", "InstancedFoliageActor"):
        print("ACTOR", a.get_class().get_name(), a.get_name(), a.get_actor_location())

reg = unreal.AssetRegistryHelpers.get_asset_registry()
for path in ("/Game/KiteDemo/Environments/Trees", "/Game/KiteDemo/Environments/Rocks",
             "/Game/KiteDemo/Environments/Foliage"):
    assets = reg.get_assets_by_path(path, recursive=True)
    meshes = [str(x.object_path) for x in assets if str(x.asset_class) == "StaticMesh"]
    print("MESHES", path, len(meshes))
    for m in meshes[:40]:
        print("   ", m)

# Terrain height grid (line traces) around the origin, 400 m steps over +-2 km.
print("HEIGHT GRID (z in m, rows = x, cols = y)")
for xi in range(-5, 6):
    row = []
    for yi in range(-5, 6):
        x, y = xi * 40000.0, yi * 40000.0
        hit = unreal.SystemLibrary.line_trace_single(
            world, unreal.Vector(x, y, 500000.0), unreal.Vector(x, y, -500000.0),
            unreal.TraceTypeQuery.TRACE_TYPE_QUERY1, False, [],
            unreal.DrawDebugTrace.NONE, True)
        row.append("%6.0f" % (hit.to_tuple()[4].z / 100.0) if hit and hit.to_tuple()[0] else "   n/a")
    print(" ".join(row))

print("API foliage:", [n for n in dir(unreal) if "Foliage" in n][:30])
print("API ISM add:", hasattr(unreal.InstancedStaticMeshComponent, "add_instance"),
      hasattr(unreal.InstancedFoliageActor, "get_instanced_foliage_actor_for_current_level")
      if hasattr(unreal, "InstancedFoliageActor") else None)
print("INSPECT DONE")

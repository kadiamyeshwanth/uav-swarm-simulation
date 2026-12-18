"""Build the SwarmSAR search map from Landscapes Pack "Mountain_01" (UE 4.27 editor Python).

Run as a commandlet (no GPU needed):

    UE4Editor-Cmd.exe D:\\UnrealProjects\\SwarmSARMountains\\SwarmSARMountains.uproject ^
        -run=pythonscript -script="<repo>\\unreal\\scripts\\build_swarmsar_map.py" -unattended -nosplash -nullrhi

What it does:
  1. Loads /Game/LandscapePackOne/Maps/Mountain_01.
  2. Samples terrain heights (line traces) over the search area and picks the flattest
     spot near the centre for the drone base; places a PlayerStart there (AirSim's origin).
  3. Scatters forest patches (Open World Demo Collection pines / hill trees) and rocks over
     the search area, avoiding steep slopes and a clear zone around the base.
  4. Saves the result as /Game/SwarmSAR/Maps/SwarmSAR_Mountain.
  5. Writes unreal/maps/swarmsar_mountain_meta.json: base location, search-area bounds and a
     ground-height grid in AirSim NED metres relative to the PlayerStart, so Python can place
     victims on the ground without extra RPC calls.

Deterministic: the same SEED gives the same map.
"""
import builtins
import json
import math
import os
import random
import time

import unreal

SRC_MAP = "/Game/LandscapePackOne/Maps/Mountain_01"
DST_MAP = "/Game/SwarmSAR/Maps/SwarmSAR_Mountain"
SEED = 20261121

AREA_HALF_M = 1200.0        # search area is a 2.4 km x 2.4 km square around the base
GRID_STEP_M = 20.0          # height-grid resolution written to the meta file
BASE_SEARCH_M = 600.0       # look for the base site within this distance of the map centre
BASE_CLEAR_M = 60.0         # no trees/rocks within this radius of the base
MAX_TREE_SLOPE_DEG = 32.0
N_FOREST_PATCHES = 28
TREES_PER_PATCH = (25, 70)
PATCH_SIGMA_M = (35.0, 90.0)
N_SCATTER_TREES = 250
N_ROCKS = 350

TREES = [  # (mesh, weight, scale range)
    ("/Game/KiteDemo/Environments/Trees/ScotsPine_01/ScotsPine_01", 4, (0.8, 1.2)),
    ("/Game/KiteDemo/Environments/Trees/ScotsPineTall_01/ScotsPineTall_01", 3, (0.8, 1.15)),
    # HillTree_02 / HillTree_Tall_02 left out: their first-use mesh build takes >20 min.
    ("/Game/KiteDemo/Environments/Trees/Tree_Stump_01/Tree_Stump_01", 1, (0.8, 1.3)),
]
ROCKS = [
    ("/Game/KiteDemo/Environments/Rocks/Boulder_05a/SM_Boulder05a", 3, (0.6, 1.4)),
    ("/Game/KiteDemo/Environments/Rocks/Medium_Boulder_001/Medium_Boulder_001", 3, (0.6, 1.5)),
    ("/Game/KiteDemo/Environments/Rocks/LargePlainsBoulder002/SM_LargePlainsBoulder002", 2, (0.5, 1.0)),
    ("/Game/KiteDemo/Environments/Rocks/GroundRevealRock001/SM_GroundRevealRock001", 2, (0.7, 1.3)),
    ("/Game/KiteDemo/Environments/Rocks/River_Rock_01/SM_River_Rock_01", 2, (0.8, 1.6)),
]

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
META_OUT = os.path.join(REPO, "unreal", "maps", "swarmsar_mountain_meta.json")
LOG_OUT = os.environ.get("SWARMSAR_BUILD_LOG", os.path.join(os.path.dirname(__file__), "build_swarmsar_map.log"))
_log = open(LOG_OUT, "w", encoding="utf-8")


def log(*args):
    builtins.print(*args, file=_log, flush=True)
    unreal.log(" ".join(str(a) for a in args))


world = None


def ground(x_cm, y_cm):
    """Terrain hit (z in cm) and surface normal at (x, y), or None."""
    hit = unreal.SystemLibrary.line_trace_single(
        world, unreal.Vector(x_cm, y_cm, 500000.0), unreal.Vector(x_cm, y_cm, -500000.0),
        unreal.TraceTypeQuery.TRACE_TYPE_QUERY1, False, [], unreal.DrawDebugTrace.NONE, True)
    if hit is None:  # line_trace_single returns None on a miss
        return None
    t = hit.to_tuple()
    if not t[0]:
        return None
    return t[4].z, t[7]  # impact point z, impact normal


def slope_deg(normal):
    return math.degrees(math.acos(max(-1.0, min(1.0, normal.z))))


def weighted(choices, rng):
    total = sum(w for _, w, _ in choices)
    r = rng.uniform(0, total)
    for item in choices:
        r -= item[1]
        if r <= 0:
            return item
    return choices[-1]


_MESHES = {}
_T0 = time.time()
_N_PLACED = 0


def place(mesh_path, scale_rng, x, y, z, rng, folder, sink_cm=0.0):
    """Spawn one StaticMeshActor at ground height z (cm). No per-actor label: renaming
    checks every actor name in the level and makes large scatters quadratic."""
    global _N_PLACED
    mesh = _MESHES.get(mesh_path)
    if mesh is None:
        mesh = _MESHES[mesh_path] = unreal.EditorAssetLibrary.load_asset(mesh_path)
    actor = unreal.EditorLevelLibrary.spawn_actor_from_object(
        mesh, unreal.Vector(x, y, z - sink_cm), unreal.Rotator(0.0, 0.0, rng.uniform(0, 360)))
    s = rng.uniform(*scale_rng)
    actor.set_actor_scale3d(unreal.Vector(s, s, s))
    actor.set_folder_path(folder)
    _N_PLACED += 1
    if _N_PLACED % 50 == 0:
        log("  placed", _N_PLACED, "in", round(time.time() - _T0, 1), "s")
    return actor


def main():
    global world
    rng = random.Random(SEED)
    unreal.EditorLoadingAndSavingUtils.load_map(SRC_MAP)
    world = unreal.EditorLevelLibrary.get_editor_world()

    # ── 1. base site: flattest 40 m patch within BASE_SEARCH_M of the centre ──────────
    best = None
    step = 4000.0  # 40 m
    r = int(BASE_SEARCH_M * 100 / step)
    for i in range(-r, r + 1):
        for j in range(-r, r + 1):
            x, y = i * step, j * step
            pts = [ground(x + dx, y + dy) for dx in (-2000, 0, 2000) for dy in (-2000, 0, 2000)]
            if any(p is None for p in pts):
                continue
            zs = [p[0] for p in pts]
            rough = max(zs) - min(zs) + 0.002 * math.hypot(x, y)  # prefer near centre
            if best is None or rough < best[0]:
                best = (rough, x, y, pts[4][0])
    _, bx, by, bz = best
    log("BASE", bx / 100, by / 100, bz / 100, "roughness_m", round(best[0] / 100, 2))

    for a in unreal.EditorLevelLibrary.get_all_level_actors():
        if a.get_class().get_name() == "PlayerStart":
            unreal.EditorLevelLibrary.destroy_actor(a)
    ps = unreal.EditorLevelLibrary.spawn_actor_from_class(
        unreal.PlayerStart, unreal.Vector(bx, by, bz + 120.0), unreal.Rotator(0, 0, 0))
    ps.set_folder_path("SwarmSAR")
    ps.set_actor_label("SwarmSAR_Base")

    # ── 2. trees in forest patches + scattered trees, rocks ──────────────────────────
    half = AREA_HALF_M * 100

    def site(x, y, max_slope):
        """Ground z (cm) if (x, y) is a valid placement site, else None."""
        if math.hypot(x - bx, y - by) < BASE_CLEAR_M * 100:
            return None
        if abs(x - bx) > half or abs(y - by) > half:
            return None
        g = ground(x, y)
        if g is None or slope_deg(g[1]) > max_slope:
            return None
        return g[0]

    # Choose every site first (cheap traces), then spawn in one pass.
    tree_sites, rock_sites = [], []
    for _ in range(N_FOREST_PATCHES):
        cx = bx + rng.uniform(-half * 0.9, half * 0.9)
        cy = by + rng.uniform(-half * 0.9, half * 0.9)
        sigma = rng.uniform(*PATCH_SIGMA_M) * 100
        for _ in range(rng.randint(*TREES_PER_PATCH)):
            x, y = rng.gauss(cx, sigma), rng.gauss(cy, sigma)
            z = site(x, y, MAX_TREE_SLOPE_DEG)
            if z is not None:
                tree_sites.append((x, y, z))
    for _ in range(N_SCATTER_TREES):
        x, y = bx + rng.uniform(-half, half), by + rng.uniform(-half, half)
        z = site(x, y, MAX_TREE_SLOPE_DEG)
        if z is not None:
            tree_sites.append((x, y, z))
    for _ in range(N_ROCKS):
        x, y = bx + rng.uniform(-half, half), by + rng.uniform(-half, half)
        z = site(x, y, 45.0)
        if z is not None:
            rock_sites.append((x, y, z))
    limit = int(os.environ.get("SWARMSAR_MAX_OBJECTS", "0")) or None  # quick timing runs
    tree_sites, rock_sites = tree_sites[:limit], rock_sites[:limit]
    log("SITES trees", len(tree_sites), "rocks", len(rock_sites), "after", round(time.time() - _T0, 1), "s")

    for x, y, z in tree_sites:
        mesh, _, sc = weighted(TREES, rng)
        place(mesh, sc, x, y, z, rng, "SwarmSAR/Trees", sink_cm=30)
    for x, y, z in rock_sites:
        mesh, _, sc = weighted(ROCKS, rng)
        place(mesh, sc, x, y, z, rng, "SwarmSAR/Rocks", sink_cm=40)
    n_trees, n_rocks = len(tree_sites), len(rock_sites)
    log("PLACED trees", n_trees, "rocks", n_rocks, "after", round(time.time() - _T0, 1), "s")

    # ── 3. save as new map ───────────────────────────────────────────────────────────
    saved = unreal.EditorLoadingAndSavingUtils.save_map(world, DST_MAP)
    log("SAVED", DST_MAP, saved)

    # ── 4. height grid in AirSim NED metres relative to the PlayerStart ──────────────
    # AirSim NED: x = north = UE +X, y = east = UE +Y, z = down = -UE Z. Origin = PlayerStart.
    origin_z = bz + 120.0
    n = int(2 * AREA_HALF_M / GRID_STEP_M) + 1
    heights = []
    for i in range(n):
        row = []
        x = bx - half + i * GRID_STEP_M * 100
        for j in range(n):
            y = by - half + j * GRID_STEP_M * 100
            g = ground(x, y)
            row.append(None if g is None else round(-(g[0] - origin_z) / 100.0, 2))
        heights.append(row)
    meta = {
        "map": DST_MAP,
        "source_map": SRC_MAP,
        "seed": SEED,
        "base_ue_cm": [bx, by, origin_z],
        "frame": "AirSim NED metres relative to PlayerStart (x north = UE +X, y east = UE +Y, z down)",
        "area_half_m": AREA_HALF_M,
        "grid_step_m": GRID_STEP_M,
        "grid_origin_ned": [-AREA_HALF_M, -AREA_HALF_M],
        "ground_z_ned": heights,
        "trees": n_trees,
        "rocks": n_rocks,
    }
    os.makedirs(os.path.dirname(META_OUT), exist_ok=True)
    with open(META_OUT, "w", encoding="utf-8") as f:
        json.dump(meta, f, separators=(",", ":"))
    log("META", META_OUT, "grid", n, "x", n)
    log("BUILD DONE")


try:
    main()
except Exception as exc:  # make failures visible in the log file
    import traceback
    log("BUILD FAILED", exc)
    log(traceback.format_exc())
    raise

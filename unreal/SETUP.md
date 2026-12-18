# Simulator setup (WP-1)

How the SwarmSAR simulation environment is built: Unreal Engine 4.27 + AirSim 1.8.1 + the Landscape Mountains map with human models. Steps marked ✅ are done on the development laptop (RTX 3050 6 GB, 16 GB RAM).

## 1. Toolchain ✅

- **Visual Studio 2022 Community 17.14**, installed to `D:\VS2022`, with:
  - workloads: *Game development with C++*, *Desktop development with C++*
  - MSVC 14.44, Windows SDK 10.0.22621 (+ 10.0.26100), .NET Framework 4.6.2 targeting pack
- Installed with:

```powershell
winget install --id Microsoft.VisualStudio.2022.Community --exact --override "--installPath D:\VS2022 --add Microsoft.VisualStudio.Workload.NativeGame --add Microsoft.VisualStudio.Workload.NativeDesktop --add Microsoft.VisualStudio.Component.Windows11SDK.22621 --add Microsoft.Net.Component.4.6.2.TargetingPack --includeRecommended --passive --norestart --wait"
```

## 2. AirSim 1.8.1 plugin ✅

```powershell
git clone --depth 1 --branch v1.8.1 https://github.com/microsoft/AirSim.git D:\AirSim
```

Build from a VS 2022 x64 developer prompt (`D:\VS2022\VC\Auxiliary\Build\vcvars64.bat`):

```bat
cd /d D:\AirSim
build.cmd --no-full-poly-car
```

- Output: `D:\AirSim\Unreal\Plugins\AirSim` (AirLib, rpclib, MavLinkCom, Eigen, Debug + Release libs).
- `--no-full-poly-car` skips the optional 37 MB car model; only multirotors are used.
- If cmd is started with `NoDefaultCurrentDirectoryInExePath` set (some sandboxed shells do this), clear it first: AirSim's scripts call each other by bare name.
- The final "Generating files for Blocks.uproject" step fails until an engine is registered. This is harmless; the plugin itself is built.

## 3. Unreal Engine 4.27.2 ✅

In the Epic Games Launcher (owner's Epic account):

1. **Unreal Engine → Library → + (Engine Versions)**. The dropdown lists "4.27.0"; picking it installs the latest hotfix, **4.27.2** (`4.27.2-18319896`). **Install** to `D:\Epic\UE_4.27`.
2. Under **Options**:
   - Keep: Core Components, Starter Content, Templates and Feature Packs (Engine Source was left on, the default).
   - Target platforms: all unticked (Android, HoloLens 2, iOS, Linux, Lumin, TVOS). Windows is always included.
   - Untick **Editor symbols for debugging** (about 40 GB).
3. Download was 8.1 GB with these options.

## 4. Map: Landscapes Pack instead of Landscape Mountains

Landscape Mountains is no longer in the launcher's Samples tab. It is now a Fab listing that supports **UE 4.4–4.24 only**, so it cannot be created for 4.27.

Replacement (both free, both support 4.27, added to the owner's Fab library):

| Pack | What it gives | Licence |
|---|---|---|
| **Landscapes Pack** (DigitalTris Studio) | 5 Mountain, 5 Snowy Mountain, Mesa, Grassland and Desert maps, each 8×8 km; 13 grass types, rocks, 8K heightfields | **CC-BY**: credit "Landscapes Pack by DigitalTris Studio" in the paper |
| **Open World Demo Collection** (Epic Games) | Photogrammetry trees, rocks and ground cover from the Kite demo, for forest cover over victims | Fab standard licence |

Rejected: *A Boy and His Kite* (4.27 OK but far too heavy for an RTX 3050 / 16 GB laptop), *City Park Environment Collection* (urban park), *Rural Australia* (needs a custom engine config).

## 5. SwarmSARMountains project ✅

`D:\UnrealProjects\SwarmSARMountains` is a C++ project with the AirSim plugin:

- `SwarmSARMountains.uproject`: module `SwarmSARMountains` (depends on `AirSim`), plugin `AirSim` enabled, SteamVR/OculusVR off.
- `Source/`: minimal game module + `SwarmSARMountains.Target.cs` / `SwarmSARMountainsEditor.Target.cs` (BuildSettingsVersion V2), modelled on AirSim's Blocks project.
- `Plugins/AirSim`: copied from `D:\AirSim\Unreal\Plugins\AirSim`.
- `Config/DefaultEngine.ini`: `GlobalDefaultGameMode=/Script/AirSim.AirSimGameMode`, so every map starts AirSim.
- Packs are added with Fab Library → **Add To Project** → SwarmSARMountains (one at a time; the launcher blocks a second add while one is downloading).

Build the editor target (about 2.5 min) from PowerShell:

```powershell
& "D:\Epic\UE_4.27\Engine\Build\BatchFiles\Build.bat" SwarmSARMountainsEditor Win64 Development "-Project=D:\UnrealProjects\SwarmSARMountains\SwarmSARMountains.uproject" -WaitMutex -FromMsBuild -Compiler=VisualStudio2022
```

- UE 4.27.2 builds with the VS 2022 toolchain (MSVC 14.44, SDK 10.0.26100). It warns "compiler newer than Visual Studio 2019"; this is harmless.
- Pass `-Project=...` as a single PowerShell argument; going through `cmd /c` with nested quotes breaks the path.

## 6. settings.json templates ✅

`unreal/settings/make_settings.py` writes `settings_{1,3,5,7,10}drones.json`:

- Vehicles `Drone1..N` (SimpleFlight) on a 3 m grid.
- Sensors: barometer, IMU, GPS, magnetometer, downward `Distance` sensor (0.2–40 m), 16-channel `LidarSensor1` (40 m).
- Cameras `"0"` (forward) and `"bottom_center"` (down; AirSim 1.8.1 only configures its built-in camera names), each with Scene, Segmentation and Infrared capture. 1280×720 for 1–3 drones, 640×480 for 5+.
- `SegmentationSettings.InitMethod = "None"`: every mesh starts at ID 0, so code tags humans with `simSetSegmentationObjectID` to get clean ground truth.
- `--clock 2.0` sets ClockSpeed for faster-than-real-time runs.

Copy the one you need to `%USERPROFILE%\Documents\AirSim\settings.json` before starting the sim.

## 7. Smoke test: Mountain_01 + AirSim ✅

Both packs are in the project: `Content/LandscapePackOne`, `LandscapePackTwo`, `WaterPlane` (Landscapes Pack, 20 maps) and `Content/KiteDemo` (Open World Demo Collection, assets only). Total 18.9 GB.

```powershell
& "D:\Epic\UE_4.27\Engine\Binaries\Win64\UE4Editor.exe" "D:\UnrealProjects\SwarmSARMountains\SwarmSARMountains.uproject" /Game/LandscapePackOne/Maps/Mountain_01 -game -windowed -ResX=1280 -ResY=720 -log
```

Result with the 5-drone settings (2026-11-21):

- Map loads in ~28 s, `Game class is 'AirSimGameMode'`, RPC on 41451.
- `listVehicles()` → Drone1..Drone5; takeoff + climb to 30 m works; Scene (1920×1080) and Segmentation images return. Screenshot: `unreal/screenshots/mountain01_scene.png`.
- The Python client needs the msgpack 1.x shim: `import swarmsar.sim.airsim_client` before using `airsim`.
- Mountain_01 has no PlayerStart, so drones spawn ~261 m above the ground and fall. Fixed in the SwarmSAR map (section 8).

## 8. SwarmSAR_Mountain map ✅

Built by two editor scripts from `/Game/LandscapePackOne/Maps/Mountain_01`:

```powershell
$uproject = "D:\UnrealProjects\SwarmSARMountains\SwarmSARMountains.uproject"
& "D:\Epic\UE_4.27\Engine\Binaries\Win64\UE4Editor.exe" $uproject -ExecCmds="py E:/project/uav_swarm_simulation/unreal/scripts/build_swarmsar_map.py"
& "D:\Epic\UE_4.27\Engine\Binaries\Win64\UE4Editor.exe" $uproject -ExecCmds="py E:/project/uav_swarm_simulation/unreal/scripts/add_victims.py"
```

- `build_swarmsar_map.py`: picks the flattest spot near the centre (valley floor, UE (−80 m, 400 m, −317 m)) and puts the PlayerStart there; scatters 1,503 Scots pines/stumps in 28 forest patches plus scattered trees and 348 rocks (Open World Demo Collection) over a 2.4 × 2.4 km area, avoiding slopes > 32° and a 60 m clear zone around the base; saves `/Game/SwarmSAR/Maps/SwarmSAR_Mountain`; writes `unreal/maps/swarmsar_mountain_meta.json` (121 × 121 ground-height grid, 20 m step, AirSim NED relative to the PlayerStart). Deterministic (seed 20261121).
- `add_victims.py`: 10 UE mannequins (`Victim_00_standing` … `Victim_09_lying`, from the engine's Third-Person template, copied to `/Game/Mannequin`).
- Run the scripts **inside the editor** (`-ExecCmds="py ..."`), not as a `-run=pythonscript -nullrhi` commandlet: spawning in the commandlet was extremely slow.
- HillTree_02 / HillTree_Tall_02 are left out: their first-use mesh build took > 20 min.
- **RAM:** the editor needs ~5–6 GB free for this map. With less, the first-use mesh/texture builds swap for an hour or crash (the laptop has 15.7 GB; keep parallel training to ≤ 3 processes).

Python side (`swarmsar/sim/scene.py`, used by `DisasterEnv.reset()`):

- Victims are sampled on the valley floor (ground within ±4 m of the base; the slopes rise to +20 m within 120 m and +127 m within 500 m) and the mannequins are moved there with `simSetObjectPose`; victim *k* gets segmentation ID 100 + *k*, everything else is 0. Unused mannequins are parked 3 km away.
- `scene.set_fog(0..1)`, `scene.set_time_of_day(hour)`.
- Collisions: AirSim keeps `has_collided` set after the drones settle onto the ground at spawn, so the env counts a collision only when `time_stamp` is newer than the last one seen (baseline taken after takeoff).

## 9. Packaged demo build ✅

```powershell
& "D:\Epic\UE_4.27\Engine\Build\BatchFiles\RunUAT.bat" BuildCookRun "-project=D:\UnrealProjects\SwarmSARMountains\SwarmSARMountains.uproject" -noP4 -platform=Win64 -clientconfig=Development -build -cook "-map=/Game/SwarmSAR/Maps/SwarmSAR_Mountain" -stage -pak -archive "-archivedirectory=D:\SwarmSARBuild" -utf8output -unattended
```

- Output: `D:\SwarmSARBuild\WindowsNoEditor\SwarmSARMountains.exe` (1.6 GB). `Config/DefaultEngine.ini` sets `GameDefaultMap` to SwarmSAR_Mountain.
- `Config/DefaultGame.ini` needs `+DirectoriesToAlwaysCook=(Path="/AirSim")`: AirSim loads `BP_FlyingPawn` by path, so without it the packaged game fails at startup ("Failed to load asset class").
- Clear `NoDefaultCurrentDirectoryInExePath` before `RunUAT.bat` (same reason as section 2).

**Launch the demo** with an explicit settings file:

```powershell
powershell -File scripts\launch_demo.ps1 -Drones 5
```

AirSim otherwise reads `settings.json` from the Windows *Documents* known folder, which on this laptop is redirected to **OneDrive** (`C:\Users\kadia\OneDrive\Documents\Airsim\settings.json`, an old March file), not `C:\Users\kadia\Documents\AirSim`.

Live check on the packaged build (2026-11-21): `DisasterEnv` reset places the mannequins at the sampled victim positions (exact), the segmentation camera sees the tagged victim, a 40-step mission ran with 0 collisions and one rescue confirmed (3.6 m localisation error). Sim runs at ~0.3× real time while 3 training processes share the CPU.

## 10. Remaining WP-1 steps

- Per-camera capture sizes from the settings templates are not applied (Scene comes back 1920×1080, Segmentation 256×144).
- Sun: the default time of day gives strong glare; demos call `scene.set_time_of_day(12)`.
- Mixamo poses (waving, partly hidden) and dust are dropped for the Monday deadline.

## 11. Disaster scenarios (configs/scenarios.yaml) - NOT ready for the paper

**Read first (corrections, 22 Nov):**
1. **Forest frames are invalid.** Median victim size is 140 px in forest vs 144 px in clear, so there is essentially no occlusion, although `frames.csv` lists 0.34-0.79. That column is the *target* passed to `apply_scenario`, never measured per frame. The canopy calibration used one mesh (ScotsPine_01) with yaw tied to direction, seen straight down; the pool alternates two meshes, scenes use random yaw, and frames are oblique. Do not fit forest curves from them.
2. **Thermal recall 1.0 is by construction.** Victim IDs (200+k, IR 219) were chosen because they exceed the detector threshold (200) on a background of 0; at the default IDs (100+k, IR ~154) recall at that threshold would be ~0. Not evidence of thermal performance. Thermal precision mainly reflects how many hot spots were placed.
3. **The map lighting changed for every scenario and for no scenario.** Making the sun/SkyLight Movable with real-time capture took one fixed view from 42.4 to 19.6 mean luminance. Env logic is unchanged; rendered images are not.
4. **Fog was calibrated on the build before that lighting change.** It was the fourth metric tried; the limits (rms <= 4, target luminance <= 150) were set after seeing the data; only 3 of 9 densities were accepted, and 30 m is interpolated. Re-measure.
5. **Night:** -5 deg was not the darkest setting tested (2 deg: 3.0, -5 deg: 3.6, -20 deg: 16.6). Why the trees look lit is untested; the sun shining from below the horizon is as plausible as the foliage material.
6. **208 frames = 16 scenes x 13 distances, one seed.** Frames within a scene are not independent; fit and test by scene. "In view" means >= 1 px (all frames have >= 36 px).
7. **YOLO recall 0 has no established cause** (mannequin, viewpoint, size and exposure were not separated). Clear frames average 52.6 luminance.

**Redo status (22 Nov):**
- **The sky light is black (found 23 Nov on screen):** `fix_scenario_lighting.py` turned on real-time capture, and the engine reports that this map has no sky it can capture, so the sky light contributes nothing. That is the likely cause of the 42 -> 20 brightness drop and the near-black ground, and the statement that ambient light follows the sun is wrong. It affects every image since that change, including the 336 clear frames.
  **Update 23 Nov 03:00:** `scripts\launch_demo.ps1 -SkyFix` passes `r.SkyLight.RealTimeReflectionCapture=0` at launch (no repackage; too little free RAM for the editor). The warning disappears, but the light changes only a little (day, drones on the ground: near-black share of the lower image half 7-21 % without, 5-17 % with; night stays black). So the black sky light is probably **not** the main cause of the 42 -> 20 drop; that cause is open. Measured on demo views only; no capture was redone.
- **Fog does not switch off (23 Nov):** after `set_fog(0)` the image stays foggy for minutes (168 -> 122 mean brightness in 30 s; three ways of switching off and hiding particles did not help); a `client.reset()` / new mission cleared it once. The fog also shows straight box edges. Any frame taken after fog without a reset, and every calibration that ran several densities in one session, may be contaminated. `verify_fog_contrast.py` should restart the simulator between densities (not changed; its no-fog drift check would void the run).
- **Root cause of the invalid frames:** with `InitMethod: None` an object that never got a segmentation ID does not block the segmentation or infrared image (a victim 3 m underground was visible, 136-144 px; 0 px after tagging `.*` with 0). `SceneController.enable_occlusion()` now tags everything first. Landscape grass was not tested. My first explanation (tree yaw / mesh) was tested and refuted. Every earlier frame is in `outputs/vision/scenarios_v1_invalid`.
- **Clear:** 336 frames (48 scenes x 7 distances) recaptured; no duplicate images, victim always >= 15 px. That cannot exclude every stale frame. **Forest, night:** waiting for RAM; the first forest attempt stopped at 0.4 GB free RAM and is set aside (`scenarios_v2_forest_partial_do_not_use`). Occlusion is measured per frame (paired images, noise about +-0.06 from the idle animation).
- **Fog densities in `scenario_calibration.json` (`fog`) are not valid visibilities**: 0.02 is about 2000 m of added haze, not 58 m. A direct 5 % contrast measurement gave no density for 30 or 60 m (not monotonic beyond 20 m). Six metrics were tried.
- **Smoke and fire** are redefined by contrast at 20 m, pre-registered in `configs/SCENARIOS.md` (fdf6789): 0.136 / 0.368, densities 0.218 / 0.129, checked once by `scripts/verify_fog_contrast.py` (view -> approve -> run; not run yet). The +-0.05 tolerance allows smoke 0.086-0.186 and fire 0.318-0.418, a uniform-haze equivalent of about 24-36 m and 52-69 m. **One tree at one spot is a weak test**; a pass supports only "contrast at 20 m in that view", never a visibility.
**Map additions** (editor scripts, run with `-ExecCmds="py <script>"`):
- `unreal/scripts/add_scenario_pools.py`: pool actors parked at UE (-3500 m, -3500 m, +500 m) and moved at runtime with `simSetObjectPose`: 40 Scots pines, 8 `P_Fire` + 8 `P_Smoke` emitters (Starter Content, copied into `Content/StarterContent`), 10 hot-spot discs. AirSim cannot create particle systems at runtime, so everything is pre-placed and cooked.
- `unreal/scripts/fix_scenario_lighting.py`: sun (DirectionalLight) and SkyLight made Movable (SkyLight real-time capture on); fire/smoke emitters scaled ×5 (at ×1 the ~1 m flames vanish in the grass from the air).

**Runtime** (`swarmsar/sim/scene.py`): `SceneController.apply_scenario(name, rng, victims)` sets the sun, fog, victim poses (standing/lying only; "sitting" needs Mixamo), canopy trees, fire/smoke ≥ 25 m from every victim and hot spots. `DisasterEnv(scenario=None)` logic is unchanged (its rendering is not, see correction 3); `DisasterEnv(scenario="fire")` builds the scenario on each reset.

**Measured calibration** (`scripts/calibrate_scenarios.py` → `unreal/maps/scenario_calibration.json`; run in ComputerVision mode via `scripts\launch_capture.ps1`, because a SimpleFlight drone falls back to its old setpoint after `simSetVehiclePose`):

| Quantity | Result | How |
|---|---|---|
| IR brightness vs segmentation ID | monotonic: ID 1 → 12, 100 → 154, 200 → 219, 255 → 244 (background 0) | victim tagged with each ID, downward camera |
| Victim / hot-spot IDs | victims 200 + k (IR ≈ 219, above the thermal detector's 200 threshold); hot spots 255 (IR 244). The default path without a scenario keeps 100 + k (IR ≈ 154: invisible to the thermal detector) | lowest ID with IR ≥ 205; hottest ID |
| Tree height | 13.1 m → forest capture altitude 23.1 m (tree top + 10 m) | side view, segmentation, pinhole |
| Canopy occlusion vs trunk offset | 0.94 at 7.5 m, 0.80 at 8.0 m, 0.41 at 8.5 m, 0.08 at 9.0 m, 0 beyond (inside the crown 0.7–0.98, not monotonic; only the edge is used) | victim pixels hidden, 4 directions × 2 poses |
| Fog density → visibility | 0.01 → 152 m, 0.02 → 58 m, 0.05 → 24 m (smoke 30 m → 0.043, fire 60 m → 0.020) | Koschmieder fit with fog colour per density on a dark pine at 10–40 m; densities ≥ 0.1 rejected (fog as dark as the pine, rms ≥ 7) |
| Night | `simSetTimeOfDay` has no effect in this map (identical luminance 12/18/20/23/02 h); the sun is rotated directly: elevation from a 45° latitude solar model, held at −5° below the horizon (not the darkest tested, see correction 5; frame luminance 64.7 at 60°, 3.0 at 2°, 3.6 at −5°, 16.6 at −20°) | frame luminance vs sun elevation |

Known limitations: the pines stay visibly lit at night (cause untested); with trees in the scene the capture altitude is max(25 m, tree top + 10 m) = 25 m (12 m above the 13 m canopy).

**Screenshots:** `unreal/screenshots/scenarios/<name>_{close,overview}_{rgb,seg,ir}.png`, `contact_sheet.png`, `scenarios.json` (`scripts/scenario_screenshots.py`).

**Measurement frames:** `scripts/capture_scenario_frames.py` → `outputs/vision/scenarios/<name>/` (208 frames per scenario: 16 episodes × 13 distances 0–60 m at 25 m altitude, camera aimed at the victim; `frames.csv` with frame, distance_m (actual pose), occlusion, hotspot_distance_m; `id_color_map.json`; per-frame meta). The victim is in view in 100 % of frames in every scenario.

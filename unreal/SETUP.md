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
- **Known issue:** Mountain_01 has no PlayerStart, so drones spawn at the world origin, ~261 m above the ground, fall, and log a collision. Fix: place a PlayerStart on the terrain (next step).

## 8. Remaining WP-1 steps

- Open a Landscapes Pack mountain map, scatter Open World Demo Collection trees, set PlayerStart, save as the SwarmSAR map.
- Add Mixamo human models (standing, lying, waving, partly hidden) with segmentation IDs for ground-truth boxes and the infrared/thermal camera.
- Enable weather (fog, dust) and time-of-day control.
- `swarmsar/env/disaster_env.py` still hardcodes `DRONE_IDS = Drone1..Drone5`; read the IDs from `getSettingsString()` so the 1/3/7/10 templates work.
- Package a standalone build to `D:\SwarmSARBuild` for experiments.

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

## 3. Unreal Engine 4.27.2 — needs the owner's Epic account

In the Epic Games Launcher:

1. **Unreal Engine → Library → + (Engine Versions)**, choose **4.27.2**, then **Install** to `D:\Epic\UE_4.27`.
2. Under **Options**:
   - Keep: Core Components, Starter Content, Templates and Feature Packs.
   - Target platform: Windows only.
   - Untick **Editor symbols for debugging** (about 40 GB).

## 4. Landscape Mountains project — needs the owner's Epic account

**Samples → Landscape Mountains → Create Project**: engine 4.27, folder `D:\UnrealProjects`, name `SwarmSARMountains`.

## 5. Remaining WP-1 steps (after 3 and 4)

- Convert the project to C++ and add the AirSim plugin; set `AirSimGameMode`.
- Add Mixamo human models (standing, lying, waving, partly hidden) with segmentation IDs for ground-truth boxes and the infrared/thermal camera.
- Enable weather (fog, dust) and time-of-day control.
- Write `settings.json` templates for 1/3/5/7/10 drones with GPS, IMU, barometer, magnetometer, distance sensor, LiDAR, and RGB + segmentation + infrared cameras.
- Package a standalone build to `D:\SwarmSARBuild` for experiments.

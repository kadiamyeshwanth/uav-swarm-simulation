# Launch the packaged SwarmSAR demo with an explicit AirSim settings file.
#
#   powershell -File scripts\launch_demo.ps1            # 5 drones (default)
#   powershell -File scripts\launch_demo.ps1 -Drones 3
#
# The settings file is passed with AirSim's -settings argument, so it does not depend on
# which Documents folder (local or OneDrive) AirSim would otherwise read.
param(
    [ValidateSet(1, 3, 5, 7, 10)][int]$Drones = 5,
    [string]$Exe = "D:\SwarmSARBuild\WindowsNoEditor\SwarmSARMountains.exe",
    [int]$ResX = 1280,
    [int]$ResY = 720,
    [switch]$SkyFix   # sky light captured once instead of in real time (the map has nothing to capture in real time)
)
$repo = Split-Path -Parent $PSScriptRoot
$settings = Join-Path $repo "unreal\settings\settings_${Drones}drones.json"
if (-not (Test-Path $Exe)) { throw "Packaged build not found: $Exe (see unreal/SETUP.md, section 9)" }
if (-not (Test-Path $settings)) { throw "Settings not found: $settings" }
$gameArgs = @("-settings=`"$settings`"", "-windowed", "-ResX=$ResX", "-ResY=$ResY")
if ($SkyFix) { $gameArgs += "-dpcvars=r.SkyLight.RealTimeReflectionCapture=0" }
Start-Process $Exe -ArgumentList $gameArgs
Write-Host "Started $Exe with $settings. AirSim listens on 127.0.0.1:41451 once the map has loaded."

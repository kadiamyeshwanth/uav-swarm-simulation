# Launch the packaged SwarmSAR build in AirSim ComputerVision mode for measurements
# (scripts/calibrate_scenarios.py, scripts/capture_scenario_frames.py): no flight physics,
# so the camera stays exactly where it is placed.
param(
    [string]$Exe = "D:\SwarmSARBuild\WindowsNoEditor\SwarmSARMountains.exe",
    [int]$ResX = 640,
    [int]$ResY = 360
)
$repo = Split-Path -Parent $PSScriptRoot
$settings = Join-Path $repo "unreal\settings\settings_capture_cv.json"
Start-Process $Exe -ArgumentList "-settings=`"$settings`"", "-windowed", "-ResX=$ResX", "-ResY=$ResY"
Write-Host "Started $Exe in ComputerVision mode with $settings"

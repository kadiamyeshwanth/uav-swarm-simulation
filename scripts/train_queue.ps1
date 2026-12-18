# Train every config × 3 seeds, at most 3 processes at a time (RAM budget on the
# 16 GB laptop: Unreal needs ~6 GB). Runs configs one after another, the 3 seeds
# of a config in parallel, at below-normal priority.
#   powershell -ExecutionPolicy Bypass -File scripts/train_queue.ps1
param([string[]]$Configs = @("gnn_ppo", "gnn_ppo_nocomm", "mha_ppo"), [int[]]$Seeds = @(0, 1, 2))
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root "venv_fresh\Scripts\python.exe"
$logs = Join-Path $root "outputs\train\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
foreach ($c in $Configs) {
  $procs = @()
  foreach ($s in $Seeds) {
    $p = Start-Process -FilePath $py -ArgumentList "scripts/train.py", "--config", "configs/$c.yaml", "--seed", "$s" `
      -WorkingDirectory $root -WindowStyle Hidden -PassThru `
      -RedirectStandardOutput "$logs\${c}_s$s.out.log" -RedirectStandardError "$logs\${c}_s$s.err.log"
    $p.PriorityClass = 'BelowNormal'
    $procs += $p
    Add-Content "$logs\queue.log" "$(Get-Date -Format s) started $c seed $s pid $($p.Id)"
  }
  $procs | Wait-Process
  Add-Content "$logs\queue.log" "$(Get-Date -Format s) finished $c"
}
Add-Content "$logs\queue.log" "$(Get-Date -Format s) queue done"

# Rebuild every learning result from scratch: baseline tuning → evaluation CSVs → tables → figures.
#   powershell -ExecutionPolicy Bypass -File scripts/make_results.ps1 [-WaitForTraining]
# With -WaitForTraining it first waits for outputs/train/logs/queue.log to say "queue done".
param([switch]$WaitForTraining)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root "venv_fresh\Scripts\python.exe"
$log = Join-Path $root "outputs\results_pipeline.log"
if ($WaitForTraining) {
  while (-not (Select-String -Path "outputs\train\logs\queue.log" -Pattern "queue done" -Quiet)) { Start-Sleep -Seconds 60 }
}
"$(Get-Date -Format s) pipeline start" | Out-File $log -Encoding utf8
& $py scripts/tune_baselines.py *>> $log
foreach ($c in "eval_fair_main", "eval_fair_parity", "eval_fair_area") {
  & $py scripts/evaluate.py --config "configs/$c.yaml" --workers 4 *>> $log
}
& $py scripts/make_tables.py --eval outputs/eval/fair_main --name fair_main *>> $log
& $py scripts/make_tables.py --eval outputs/eval/fair_parity --name fair_parity *>> $log
& $py scripts/make_tables.py --eval outputs/eval/fair_area --name fair_area *>> $log
& $py scripts/make_figures.py *>> $log
"$(Get-Date -Format s) pipeline done" | Out-File $log -Append -Encoding utf8

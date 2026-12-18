# Rebuilding the FastEnv legacy fair tables

These instructions regenerate the published main, parity and area tables from archived episode CSVs. The names `fair_*` identify the legacy benchmark with separately tuned baselines. The legacy information model still exposes privileged state as documented in the results README. The commands below were checked against the generator source and the published table files. They were not executed during this handoff. [Legacy results README](../../../results/README.md) · [Pipeline](../../../scripts/make_results.ps1) · [Table generator](../../../scripts/make_tables.py)

## Inputs and provenance

Run PowerShell from the repository root with its existing `venv_fresh` environment. Use the archived legacy logs associated with the published tables. Each setup's recorded `eval_config.yaml`, when available, provides the evaluation command, checkpoint list, seeds, and recorded Git revision. Record the table-generator revision separately if it differs. The repository pins NumPy, pandas and SciPy in `requirements.txt`. Exact input hashes and the historical generator revision were not independently recovered for this handoff. [Evaluator](../../../scripts/evaluate.py) · [Dependencies](../../../requirements.txt)

| Setup | Episode input read by the generator | Output prefix |
| --- | --- | --- |
| Main | `outputs/eval/fair_main/episodes.csv` | `fair_main` |
| Parity | `outputs/eval/fair_parity/episodes.csv` | `fair_parity` |
| Area | `outputs/eval/fair_area/episodes.csv` | `fair_area` |

The published Markdown tables identify these files and report 1,170 input rows per setup. The rows cover the same 30 episode seeds for each method and swarm size, with additional rows for the learned checkpoints. The generator averages those checkpoint rows by episode seed before calculating the main means and paired tests. [Main table](../../../results/tables/fair_main_table.md) · [Parity table](../../../results/tables/fair_parity_table.md) · [Area table](../../../results/tables/fair_area_table.md) · [Table generator](../../../scripts/make_tables.py)

## PowerShell commands

Use the three table invocations from `make_results.ps1`. The supported `--out` argument sends the rebuilt files to a fresh temporary directory for comparison. The generator defaults to writing directly to `results/tables`. [Pipeline](../../../scripts/make_results.ps1) · [Table generator](../../../scripts/make_tables.py)

```powershell
Set-Location -LiteralPath 'E:\project\uav_swarm_simulation'
$py = Join-Path (Get-Location) 'venv_fresh\Scripts\python.exe'
$rebuilt = Join-Path $env:TEMP ('swarmsar-fair-tables-' + [guid]::NewGuid().ToString('N'))

& $py scripts/make_tables.py --eval outputs/eval/fair_main --name fair_main --out $rebuilt
if ($LASTEXITCODE -ne 0) { throw 'fair_main table rebuild failed' }

& $py scripts/make_tables.py --eval outputs/eval/fair_parity --name fair_parity --out $rebuilt
if ($LASTEXITCODE -ne 0) { throw 'fair_parity table rebuild failed' }

& $py scripts/make_tables.py --eval outputs/eval/fair_area --name fair_area --out $rebuilt
if ($LASTEXITCODE -ne 0) { throw 'fair_area table rebuild failed' }

$rebuilt
```

The full `make_results.ps1` wrapper also tunes baselines, evaluates checkpoints, and builds figures. Table regeneration starts with the existing episode CSVs and needs only the three commands above. [Pipeline](../../../scripts/make_results.ps1)

## Verify the rebuilt artifacts

Each prefix produces `_summary.csv`, `_table.md`, `_table.tex`, `_tests.csv`, and `_seed_spread.csv`. In the published artifacts, each summary has 21 data rows, each test CSV has 18 tests with 30 episode pairs per test, and each seed-spread CSV has 27 data rows. The paired difference is method minus lawnmower. The generator uses paired Wilcoxon tests and applies Holm correction within each setup. Keep the full-horizon scores for unfinished episodes in the input. [Table generator](../../../scripts/make_tables.py) · [Main summary](../../../results/tables/fair_main_summary.csv) · [Main tests](../../../results/tables/fair_main_tests.csv) · [Main seed spread](../../../results/tables/fair_main_seed_spread.csv) · [Parity summary](../../../results/tables/fair_parity_summary.csv) · [Parity tests](../../../results/tables/fair_parity_tests.csv) · [Parity seed spread](../../../results/tables/fair_parity_seed_spread.csv) · [Area summary](../../../results/tables/fair_area_summary.csv) · [Area tests](../../../results/tables/fair_area_tests.csv) · [Area seed spread](../../../results/tables/fair_area_seed_spread.csv)

In the same PowerShell session, compare each rebuilt artifact against its published counterpart.

```powershell
foreach ($setup in 'main','parity','area') {
  foreach ($suffix in 'summary.csv','table.md','table.tex','tests.csv','seed_spread.csv') {
    $name = "fair_${setup}_$suffix"
    $published = Join-Path 'results\tables' $name
    $generated = Join-Path $rebuilt $name
    [pscustomobject]@{
      File = $name
      SameSHA256 = (Get-FileHash -LiteralPath $published -Algorithm SHA256).Hash -eq
                   (Get-FileHash -LiteralPath $generated -Algorithm SHA256).Hash
    }
  }
}
```

When hashes differ, compare the CSV rows and numeric columns before interpreting a difference as a changed result. The current generator's Markdown note references `configs/baseline_params*.yaml`. The published tables reference `configs/baseline_params.yaml`, so that wording alone can make the Markdown hashes differ. Verify the two inputs and revisions if numeric fields differ. [Table generator](../../../scripts/make_tables.py) · [Published main table](../../../results/tables/fair_main_table.md)

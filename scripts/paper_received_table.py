"""Write paper/received_table.tex and paper/table_runs.tex from results/received/ (final leak-free evaluation).
Run after scripts/analyse_final.py has produced primary_tests.csv and per_training_seed_means.csv."""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "received"
DST = ROOT / "paper"
NAME = {"gnn_ppo": "GNN-PPO", "mha_ppo": "MHA-PPO"}


def pv(x: float) -> str:
    return "$<$0.001" if x < 0.001 else f"{x:.3f}"


def main() -> None:
    f = SRC / "primary_tests.csv"
    if not f.exists():
        print("no", f, "- nothing written")
        return
    with f.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = ["\\begin{table*}[t]\centering\small",
           "\caption{Leak-free (received) mode, held-out seeds 11000--11029, evaluated once. Mean time to all victims rescued (s) "
           "with unfinished episodes counted as 300~s; difference to the tuned lawnmower with a 95\% bootstrap interval; "
           "Holm-adjusted Wilcoxon $p$ over 18 tests; fraction of unfinished episodes (policy / lawnmower). "
           "Each learned row averages three training runs per episode.}\label{tab:received}",
           "\\begin{tabular}{llrrrrrr}\\toprule",
           "Setup & $N$ & Method & Mean & Lawnm. & Diff [95\% CI] & $p_{\mathrm{Holm}}$ & Unfinished\\\midrule"]
    last = None
    for r in rows:
        if last and r["setup"] != last:
            out.append("\\addlinespace")
        last = r["setup"]
        out.append(f"{r['setup'].capitalize()} & {r['n_drones']} & {NAME.get(r['method'], r['method'])} & "
                   f"{float(r['mean']):.1f} & {float(r['lawnmower_mean']):.1f} & {float(r['diff']):.1f} "
                   f"[{float(r['diff_lo']):.1f}, {float(r['diff_hi']):.1f}] & {pv(float(r['wilcoxon_p_holm18']))} & "
                   f"{100 * float(r['unfinished']):.0f}\% / {100 * float(r['lawnmower_unfinished']):.0f}\%\\\\")
    out.append("\\bottomrule\end{tabular}\end{table*}")
    (DST / "received_table.tex").write_text("\n".join(out) + "\n", encoding="utf-8")

    g = SRC / "per_training_seed_means.csv"
    with g.open(newline="", encoding="utf-8") as fh:
        runs = list(csv.DictReader(fh))
    out = ["\\begin{table}[t]\centering\small",
           "\caption{Main setup, held-out seeds: mean time (s) of each training run separately. Runs either learned the task "
           "or did not; an average over runs describes none of them.}\label{tab:runs}",
           "\\begin{tabular}{llrrr}\\toprule", "Method & Run & 3 drones & 5 drones & 10 drones\\\midrule"]
    for r in runs:
        out.append(f"{NAME.get(r['method'], r['method'])} & {int(float(r['train_seed']))} & {float(r['main_3']):.1f} & "
                   f"{float(r['main_5']):.1f} & {float(r['main_10']):.1f}\\\\")
    out.append("\\bottomrule\end{tabular}\end{table}")
    (DST / "table_runs.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("wrote received_table.tex and table_runs.tex,", len(rows), "rows")


if __name__ == "__main__":
    main()

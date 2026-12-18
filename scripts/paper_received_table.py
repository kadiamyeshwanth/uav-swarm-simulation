"""Write paper/received_table.tex and paper/table_runs.tex from results/received/ (final received-message evaluation).

Run after scripts/analyse_final.py has produced primary_tests.csv and per_training_seed_means.csv.
All LaTeX is written as raw strings: a plain "\\b" or "\\t" would silently become a control character.
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "received"
DST = ROOT / "paper"
NAME = {"gnn_ppo": "GNN-PPO", "mha_ppo": "MHA-PPO"}
EOL = r"\\"


def pv(x: float) -> str:
    return r"$<$0.001" if x < 0.001 else f"{x:.3f}"


def read(path: Path) -> list:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    f = SRC / "primary_tests.csv"
    if not f.exists():
        print("no", f, "- nothing written")
        return
    rows = read(f)
    out = [
        r"\begin{table*}[t]\centering\small",
        r"\caption{Received-message protocol, FastEnv, held-out seeds 11000--11029, evaluated once. Mean horizon-penalized "
        r"time to all victims rescued (s; unfinished episodes count as 300~s); each learned row averages the scores of "
        r"three training runs per episode seed ($n=30$ paired episode seeds). Difference to the tuned lawnmower with a "
        r"paired percentile-bootstrap 95\% interval (10\,000 resamples); Wilcoxon $p$ with Holm adjustment over one family "
        r"of 18 tests. Unfinished: fraction of the 90 learned checkpoint--episode runs (3 runs $\times$ 30 seeds) / of the "
        r"30 lawnmower episodes. $N$ is the swarm size.}\label{tab:received}",
        r"\begin{tabular}{llrrrrrr}\toprule",
        r"Setup & $N$ & Method & Mean & Lawnmower & Diff [95\% CI] & $p_{\mathrm{Holm}}$ & Unfinished " + EOL + r"\midrule",
    ]
    last = None
    for r in rows:
        if last and r["setup"] != last:
            out.append(r"\addlinespace")
        last = r["setup"]
        out.append(
            f"{r['setup'].capitalize()} & {r['n_drones']} & {NAME.get(r['method'], r['method'])} & "
            f"{float(r['mean']):.1f} & {float(r['lawnmower_mean']):.1f} & {float(r['diff']):.1f} "
            f"[{float(r['diff_lo']):.1f}, {float(r['diff_hi']):.1f}] & {pv(float(r['wilcoxon_p_holm18']))} & "
            + f"{100 * float(r['unfinished']):.0f}" + r"\% / " + f"{100 * float(r['lawnmower_unfinished']):.0f}" + r"\% " + EOL)
    out.append(r"\bottomrule\end{tabular}\end{table*}")
    (DST / "received_table.tex").write_text("\n".join(out) + "\n", encoding="utf-8")

    runs = read(SRC / "per_training_seed_means.csv")
    out = [
        r"\begin{table}[t]\centering\small",
        r"\caption{Received-message protocol, Main setup, held-out seeds 11000--11029: mean horizon-penalized time (s) of each "
        r"training run on its own (30 episode seeds, unfinished = 300~s), by swarm size. Descriptive values of fixed "
        r"checkpoints.}\label{tab:runs}",
        r"\begin{tabular}{llrrr}\toprule",
        r"Method & Training seed & 3 drones & 5 drones & 10 drones " + EOL + r"\midrule",
    ]
    for r in runs:
        out.append(f"{NAME.get(r['method'], r['method'])} & {int(float(r['train_seed']))} & {float(r['main_3']):.1f} & "
                   f"{float(r['main_5']):.1f} & {float(r['main_10']):.1f} " + EOL)
    out.append(r"\bottomrule\end{tabular}\end{table}")
    (DST / "table_runs.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("wrote received_table.tex and table_runs.tex,", len(rows), "rows")


if __name__ == "__main__":
    main()

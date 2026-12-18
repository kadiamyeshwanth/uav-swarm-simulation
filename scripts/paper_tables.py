"""Write paper/table_methods.tex and paper/table_tests.tex from results/tables/fair_*_{summary,tests}.csv."""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results" / "tables"
OUT = ROOT / "paper"
M = [("random", "Random"), ("star_sweep", "Star sweep"), ("lawnmower", "Lawnmower"), ("greedy", "Greedy"),
     ("mha_ppo", "MHA-PPO"), ("gnn_ppo", "GNN-PPO"), ("gnn_ppo_nocomm", "GNN-PPO, no comm.")]


def rd(name):
    with (T / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pv(x):
    x = float(x)
    return "$<$0.001" if x < 0.001 else f"{x:.3f}"


def mean_p(sm, ts, n, m):
    return f"{float(sm[(n, m)]['time_to_all_rescued_s_mean']):.1f} ({pv(ts[(n, m)]['wilcoxon_p_holm'])})"


def main() -> None:
    s = {(int(r["n_drones"]), r["method"]): r for r in rd("fair_main_summary.csv")}
    out = ["\\begin{table*}[t]\\centering\\small",
           "\\caption{First implementation (legacy information model), FastEnv, Main setup, seeds 9000--9029 (30 paired "
           "episode seeds). Mean horizon-penalized time to all victims rescued in seconds $\\pm$ 95\\% Student-$t$ "
           "interval, with the fraction of unfinished episodes in brackets (for learned rows, of the 90 checkpoint--episode "
           "runs). Unfinished episodes count as 300~s.}\\label{tab:methods}",
           "\\begin{tabular}{lccc}\\toprule", "Method & 3 drones & 5 drones & 10 drones\\\\\\midrule"]
    for k, name in M:
        cells = []
        for n in (3, 5, 10):
            r = s[(n, k)]
            cells.append(f"{float(r['time_to_all_rescued_s_mean']):.1f} $\\pm$ {float(r['time_to_all_rescued_s_ci95']):.1f} "
                         f"[{100 * float(r['all_rescued_censored_frac']):.0f}\\%]")
        out.append(f"{name} & " + " & ".join(cells) + "\\\\")
    out.append("\\bottomrule\\end{tabular}\\end{table*}")
    (OUT / "table_methods.tex").write_text("\n".join(out) + "\n", encoding="utf-8")

    out = ["\\begin{table}[t]\\centering\\small",
           "\\caption{First implementation (legacy information model), FastEnv: mean horizon-penalized time to all rescued "
           "(s; unfinished = 300~s) for the tuned lawnmower and the two PPO policies, seeds 9000--9029. In brackets: "
           "Holm-adjusted Wilcoxon $p$ against the lawnmower. The Holm family of each setup has 18 tests (six methods "
           "$\\times$ three swarm sizes); only the two PPO comparisons are shown. $N$ is the swarm size.}\\label{tab:tests}",
           "\\begin{tabular}{llrrr}\\toprule", "Setup & $N$ & Lawnmower & GNN-PPO & MHA-PPO\\\\\\midrule"]
    for setup in ("main", "parity", "area"):
        sm = {(int(r["n_drones"]), r["method"]): r for r in rd(f"fair_{setup}_summary.csv")}
        ts = {(int(r["n_drones"]), r["method"]): r for r in rd(f"fair_{setup}_tests.csv")}
        for n in (3, 5, 10):
            out.append(f"{setup.capitalize()} & {n} & {float(sm[(n, 'lawnmower')]['time_to_all_rescued_s_mean']):.1f} & "
                       f"{mean_p(sm, ts, n, 'gnn_ppo')} & {mean_p(sm, ts, n, 'mha_ppo')}\\\\")
        if setup != "area":
            out.append("\\addlinespace")
    out.append("\\bottomrule\\end{tabular}\\end{table}")
    (OUT / "table_tests.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("tables written")


if __name__ == "__main__":
    main()

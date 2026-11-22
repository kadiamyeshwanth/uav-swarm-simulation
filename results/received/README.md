# Leak-free mode: final result (seeds 11000-11029, evaluated once, 23 Nov 2026)

Protocol: `configs/RETRAIN_PROTOCOL.md` (amended before training; commit 0ffa11e). Run: `scripts/run_full.py`, log `outputs/train/full.log`
(DONE 01:58, no retry, no resume). Code under swarmsar/env, agents, evaluation and the run scripts is unchanged since launch (9da2060).

## Result (pre-written analysis, `primary_tests.csv`)
**Negative.** Averaged over the three training seeds, GNN-PPO and MHA-PPO are significantly slower than the tuned lawnmower in all 18 tests
(Holm-adjusted p <= 0.0002) and leave 26-67 % of episodes unfinished; lawnmower finishes all of them.

| Mean horizon-penalised time (s) | Lawnmower | GNN-PPO | MHA-PPO |
|---|---|---|---|
| main 3 / 5 / 10 drones | 38.7 / 28.4 / 21.8 | 212 / 203 / 203 | 215 / 201 / 206 |
| parity 3 / 5 / 10 | 24.8 / 18.5 / 13.6 | 137 / 117 / 95 | 128 / 114 / 89 |
| area 3 / 5 / 10 | 43.5 / 28.4 / 24.4 | 218 / 205 / 206 | 216 / 207 / 207 |

## Why: 4 of the 6 training runs had not learned the task after 1M steps
Within each encoder, 1 of 3 seeds reached full success in training and evaluation (GNN seed 2, MHA seed 3); the other two end at 38-66 % training success
(`progress.csv`). All four pilot runs (seed 0) had reached high success, so the pilot gave no warning of this. Success took off between 0.25M and 0.75M
steps in the runs that learned; the runs that failed show no such rise by 1M.
This is a limit of the run length (1M steps, my choice for the deadline, in the amendment) and possibly of the reward; no test of a longer run was made.

## Exploratory, not a claim
The two runs that learned (chosen here by looking at the result) have mean times close to lawnmower at 3-5 drones and lower at 10 in main
(GNN seed 2: 45.5 / 29.0 / 18.8 s, MHA seed 3: 44.7 / 28.2 / 18.5 s, lawnmower 38.7 / 28.4 / 21.8 s). Reporting only these would be outcome selection.
Pilot numbers (`outputs/eval/pilot/`, tuning seeds, seed 0) are not results.

## Also
- Earlier legacy-mode results (`results/README.md`) have information leaks and are not comparable.
- 11000-11029 is now a seen block. Any further training needs a new pre-declared seed block, and would be post hoc to this result.

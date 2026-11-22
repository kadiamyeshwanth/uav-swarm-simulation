# Read before using results/tables/*_table.md or *_tests.csv

**Those tables overstate PPO vs lawnmower. Do not quote "PPO beats lawnmower" from them.**

1. Unequal speed: PPO may fly 15 m/s; lawnmower and greedy were fixed at 12 m/s.
2. Untuned lawnmower: lanes 10 m apart, although victims are heard at 25 m.
3. The p-values and CIs pool 3 training seeds x the same 30 episodes as 90 independent samples (and do not pair).
4. The main scenario (25 m hearing, 5 victims) was picked from 3 candidates (parity, 25 m, 15 m) after looking at
   baselines on seeds 1000-1007, which are also evaluation seeds.
   No PPO run had been seen then. At the original parity settings PPO and lawnmower are indistinguishable.
5. The claim "at parity every method incl. random finds everyone in 10-30 s" was FALSE: random rescues 92% and takes
   129 s on average (parity_table.md). The scripted sweeps do take 20-35 s.
6. The no-comms ablation also removes the env's scripted rescue broadcasts, map sharing and hand-overs, so it is not
   only about the policy's learned messages. Its seeds differ a lot (5 drones: 97 / 48 / 56 s).

Fair re-check: `outputs/eval/fairness/fairness_check.py` + `analyse.py`. 5 lane spacings x 2 speeds tuned on seeds
5000-5029, tested on 1000-1029; same speed cap for both sides; training seeds averaged per episode, paired Wilcoxon
(n=30), Holm over 20 comparisons -> `paired_vs_tuned_lawnmower.csv`. Best spacing was 50 m, the widest tried (40 m at
parity), so lawnmower may still be under-tuned.
Result: 3 drones lawnmower faster (42 vs 51 s at 15 m/s; Holm-adjusted p 0.5-1.0); 5 drones no difference in any
scenario; 10 drones PPO faster (18 vs 23 s, adjusted p 0.015-0.032). Only lawnmower was tuned, and for greedy only speed.

# Learning results (FastEnv), fair comparison, 22 Nov 2026

**Newest result: `received/README.md` (leak-free mode, 23 Nov 2026). Negative: retrained PPO is far slower than the tuned lawnmower; 4 of 6 runs did
not learn in 1M steps.** Everything below is the earlier `legacy` mode, which has the information leaks listed at the end.

Tables: `tables/fair_{main,parity,area}_*`. Figures: `figures/`. Rebuild: `scripts/make_results.ps1`.
`superseded_unfair/` holds the first, misleading tables (see its READ_FIRST.md). **Do not cite them.**

## Protocol
- Lawnmower (lane spacing x speed) and greedy (speed) were tuned per setup and swarm size on seeds 5000-5029
  (333 settings, all kept in `outputs/eval/tuning/episodes.csv`). Every chosen lane spacing is inside the grid;
  speeds at the edge are the shared 15 m/s cap. star_sweep (12 m/s) is not tuned; random has nothing to tune.
- The final evaluation ran once on seeds 9000-9029 (30 episodes per method, size and setup), not used before.
- 3 training seeds are averaged per episode, so n = 30. Tests vs lawnmower: paired Wilcoxon, Holm within each table
  (18 tests per setup). Policies were trained only on the main setup with 5 drones: 3 and 10 drones, parity and
  area are transfer.

## Mean time to all rescued (s), and Holm-adjusted p vs tuned lawnmower
| Setup | Drones | Lawnmower | GNN-PPO (p) | MHA-PPO (p) |
|---|---|---|---|---|
| main | 3 | 40.6 | 57.9 (0.0002) slower | 51.3 (0.012) slower |
| main | 5 | 29.0 | 33.6 (0.12) | 33.0 (0.13) |
| main | 10 | 22.9 | 18.6 (0.012) faster | 18.7 (0.008) faster |
| parity | 3 / 5 / 10 | 22.9 / 20.1 / 14.7 | 22.1 / 21.2 / 13.5 (1.0) | 23.5 / 22.3 / 13.6 (1.0) |
| area | 3 | 46.3 | 54.9 (0.22) | 58.0 (0.010) slower |
| area | 5 | 31.0 | 34.2 (0.22) | 34.5 (0.22) |
| area | 10 | 42.3 (median 23.7) | 19.4 (0.010) faster | 21.7 (0.22) |

## What can be claimed
- PPO (either encoder) beats a tuned lawnmower only at 10 drones in the main setup (and GNN-PPO at 10 drones, area).
- At 3 drones the tuned lawnmower is faster in the main setup; at 5 drones (the training size) there is no
  significant difference, with lawnmower nominally ahead. At the original (parity) settings nothing differs.
- MHA-PPO and GNN-PPO perform alike here; no test between them was planned.

## Caveats
- Area, 10 drones: lawnmower's mean is inflated by 2 of 30 episodes that missed a victim (300 s); without them it is
  23.9 s. Its tuned 80 m lanes sit just before a cliff (90 m: 60.6 s on tuning seeds). That gap is in the tuned method,
  so it is reported, not corrected; medians and these exclusions are post hoc.
- Victims are sampled uniformly in radius in main/parity (denser near the centre per m2); area removes that.
- gnn_ppo_nocomm removes the scripted broadcasts, map sharing and battery hand-overs as well as the learned messages;
  it is slower than lawnmower at every size in main (10 drones: p 0.044) and at 3 and 5 in area, with large seed spread (main, 5 drones: 73 / 36 / 43 s).
- The main setup was chosen from 3 candidates using baselines on seeds 1000-1007, before any PPO run.
- Episode return plateaus after about 0.2 M of 7 M steps, and the no-comms runs reach a *higher* return while being slower:
  the reward (coverage gain) does not track rescue time well.
- Everything is FastEnv (point masses, simulated WP-0 sensors), not AirSim.

## Open information leaks (Codex review `coordination/review_T3.md`, confirmed in code by Claude; fixed only in `info_model: received`)
These results describe the code as it is. Until fixed, they cannot be claimed for a realistic radio channel.
- GNN layers read neighbours' current full local features, and three layers pass information three hops in one step; packets only carry positions and maps.
- Every PPO drone observes the global fraction of rescued victims. Hiding it (20 episodes, seeds 7000-7019, one checkpoint each, not retrained) changed the mean from 37.4 to 29.4 s (GNN) and from 34.0 to 42.6 s (MHA).
- Scripted reroute and battery hand-over read other drones' true state, for every method.
- Coverage reward credits overlapping new cells to the lower-numbered drone (training only).
- Episodes that miss a victim count as 300 s; "first response" is detection-to-confirmation among rescued victims only.
- An earlier statement that the policy sees only on-board information was wrong.

# Retraining protocol (leak-free FastEnv)

Written 22 Nov 2026, before any code of this mode has been trained and before any of its numbers exist.
Committed by the project session before the first training step. Anything changed afterwards is listed
in "Amendments" with the date and the reason. Background: `coordination/review_T3.md`, `results/README.md`.

## 1. Scope

- **This protocol covers a pilot only.** No full training, and no evaluation on the final seeds, without the owner.
- New mode behind a flag, `info_model: received` (default `legacy`, which must stay bit-for-bit identical to
  `tests/data/fast_env_golden.json`). Old results stay as they are: they are `legacy` results.
- Setup for the pilot: the main setup (5 victims, 25 m hearing, ring 10-135 m, 10 % packet loss, 5 drones, 300 s), the
  WP-0 proxy sensors. Those sensors are simulated from the true victim position; this is FastEnv, not AirSim.
  Their proxies stay: range/bearing/VAD from the nearest unrescued victim, confirmation when within 10 m.

## 2. Information model (`info_model: received`)

Each drone knows only its own state, its own sensors, and the messages it has received. Every drone broadcasts one
state message per step; each copy is lost independently with probability `packet_loss` (Bernoulli), beyond 300 m it
is always lost. Receivers keep the newest message per neighbour with its send step.

| Content of a state message | Used for |
|---|---|
| position, velocity, battery, mission state, delegated flag, step sent | neighbour tokens, helper choice |
| coverage map known to the sender (one hop per step; content may be older) | coverage features, greedy |
| set of rescue events known to the sender, and the estimated position of each | rescued count, releasing helpers |
| `accepted_from` (whose hand-over request I follow) | acknowledgement |

Rules:
- (a) **Rescued count** in the observation = rescue events known to that drone (own + received), divided by 10. The
  number of missing people is not assumed known. (Legacy: true global fraction.)
- (b) **Neighbour features** for both encoders come from the table above, with their age. One hop per environment
  step: no same-step multi-hop, no neighbour's neighbour, no learned embedding is transmitted. Tokens older than 50
  steps (10 s) are dropped. GNN = 3 stacked edge-aware attention layers of the own node over received tokens (star
  graph); MHA = one multi-head cross-attention over the **same** tokens plus a null token. They differ only in this.
- (c) **Helper choice and hand-over** use only received state: the 2 nearest free drones are chosen from table
  entries not older than 25 steps; the receiver accepts only if it is itself free. A hand-over request is repeated
  each step until an acknowledgement is received (timeout 50 steps). No live read of another drone.
- (d) **Release of helpers** after a rescue happens when the helper has received the rescue event (own table), not
  instantly. (Not in the review; found while reading the code.)
- (e) **Coverage credit** (training reward only): a cell newly covered by several drones in the same step is split equally.
- Metric names: `time_to_all_rescued_s` is reported as *horizon-penalised time* (300 s counted for unfinished episodes)
  next to the unfinished fraction; `first_response_time_s` is renamed `detection_to_confirmation_s` (rescued victims
  with a recorded first VAD only), with counts. The old names stay in legacy output.
- Declared assumptions, common to all methods: short-range proximity sensing of other drones (separation layer, 14 m);
  a rescued victim stops calling; the mission plan may assign lawnmower strips from the known start positions; the
  simulator ends the episode when all victims are rescued (drones are not told).
- The critic sees the true global state, in training only.
- Same limits apply to every baseline (their only shared input is the coverage map).
- Codex's message channel may replace the simple one if the project session approves it after testing; the loss stays
  Bernoulli for the pilot, and the switch happens before any pilot run, or else it is an amendment.

Ablation flags (independent): `policy_comms: false` hides all received content from the policy input (tokens, shared map,
received rescues), scripted help unchanged. `scripted_help: false` disables helper reroutes and hand-overs, state messages
unchanged. Neither is trained in the pilot.

## 3. Reward

Uses ground truth (how many victims are unrescued), in training only. Let V = number of victims, U = unrescued victims,
R = rescues this step (any drone), C_i = own collisions, N_i = split newly covered cells, dt = 0.2 s. Every drone gets:

    r_i = - w_t * dt * U / V  +  w_r * R / V  -  w_c * C_i  +  w_n * N_i

`w_t = 1, w_r = 10, w_c = 5`. No speed term, no distance-to-victim shaping. The first term makes the total equal the time
integral of the unrescued fraction. At most 3 candidates, all logged and reported:

| Candidate | w_n (per split cell) |
|---|---|
| A | 0 |
| B | 0.005 |
| C | 0.02 |

Not multiplied by anything except `reward_scale: 1.0` in PPO (the old 0.1 belonged to the old reward).

## 4. Pilot

- Fixed for all runs, not tuned: seed 0, 1,000,000 environment steps (LR annealed over 1M), gamma 0.995 (old 0.99; the
  return horizon of 20 s was shorter than a typical rescue time), everything else as in `configs/mha_ppo.yaml` /
  `gnn_ppo.yaml` (8 envs, rollout 256, GAE 0.95, clip 0.2, entropy 0.01, 4 epochs, 4 minibatches, hidden 64, 4 heads).
  One process at a time, checkpoints saved, resumable (a resumed run continues the optimiser and counters, but its random
  stream is restarted; recorded in the run's config).
- Runs, in order: MHA-A, MHA-B, MHA-C; then GNN with the selected reward. Four runs. No other runs.
- Evaluated at the final checkpoint only (no checkpoint picking), deterministic policy, 5 drones, seeds **5000-5029**.
- Selection of the reward: lowest mean horizon-penalised time of MHA on 5000-5029. Nothing else decides.
- A run is stopped and reported as failed if losses become non-finite. Otherwise runs go to 1M steps.
- Lawnmower and greedy are retuned in the new mode first, on 5000-5029, with the existing grid (`scripts/tune_baselines.py`).
  On these seeds the comparison is optimistic for both sides (lawnmower is tuned there, the reward is selected there), so the
  pilot numbers are for a go/no-go view only and are never reported as results.
- Reported: all four runs' 5-drone means, medians, unfinished fraction, collisions, energy and coverage, whichever way they
  go. 3 and 10 drones are printed as descriptive extras.

## 5. Stop rule and what comes after

- The pilot ends here: report, then stop. The owner decides about full training.
- My recommendation is fixed in advance: **suggest full training only if** the selected MHA or GNN has a mean
  horizon-penalised time at 5 drones not worse than 1.10 x retuned lawnmower and an unfinished fraction of at most 0.05.
  Otherwise I recommend not to train further and to report the pilot as it is.
- If the owner says yes: full training on seeds 0-2 at 5 drones, final checkpoints, and **one** final evaluation on
  **11000-11029** for 3/5/10 drones in the main, parity and area setups, with lawnmower/greedy tuned on 5000-5029 in the new mode.
  Primary comparison: MHA and GNN vs tuned lawnmower, paired by episode, training seeds averaged per episode, horizon-penalised
  time, Wilcoxon, Holm over those 18 tests, plus the unfinished fraction. Anything else is labelled exploratory.
- Seeds already seen and never used for final numbers: 1000-1029, 5000-5029 (tuning), 7000-7019, 9000-9029. 11000-11029 is
  evaluated once, after everything above is frozen.

## 6. Amendments

- 22 Nov 2026, review note before any training (Claude, project session): the reward is selected on MHA and then used for GNN, which favours MHA; and the star-graph GNN has no multi-hop information, so "GNN vs MHA" here compares two ways of reading the same received messages, not graph communication in general. Both limits are stated with any result.
- 22 Nov 2026, deviation reported by the learning session: after the protocol commit it ran one plumbing smoke not listed here (MHA-A config, seed 99, about 37k steps, then a ~2k-step resume check; outputs deleted). It saw training-time numbers and reports that it changed nothing because of them.
- 22 Nov 2026, before the pilot: the simple Bernoulli table (`swarmsar/env/received.py`) is used, not Codex's channel; energy stays linear. Rescue events carry the true victim index, so duplicate reports are merged perfectly (declared assumption).
- 22 Nov 2026, before any full-training step, after the pilot was read (learning session; owner said yes to full training):
  - The pilot numbers are in `outputs/eval/pilot/`; GNN-A met the 1.10 x rule, MHA-A did not. Reward A for both encoders.
  - **Run length 1,000,000 steps per run** (section 5 did not fix it), the same as the pilot, for both encoders: the deadline is Monday 06:00
    and it is the length the go decision was made on. Configs: `configs/full_{mha,gnn}.yaml` = the pilot_*_a configs unchanged.
  - **Training seeds 1, 2, 3 instead of 0, 1, 2.** Seed 0 was used in the pilot that chose the reward and triggered the go decision, so
    reusing it would favour whichever encoder was lucky there. This deviates from section 5; seed 0's final checkpoints are not used.
  - The final evaluation runs once on 11000-11029 only if all six runs have a final checkpoint; otherwise it does not run.
  - Lawnmower and greedy are tuned in received mode on 5000-5029 for main, parity and area (same grid); main was tuned for the pilot.
  - The primary analysis is `scripts/analyse_final.py`, written before the evaluation: 18 tests (2 encoders x 3 sizes x 3 setups) with Holm over all of them.
    Everything else in the tables is exploratory.

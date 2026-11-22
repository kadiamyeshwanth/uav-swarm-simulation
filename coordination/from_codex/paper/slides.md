# SwarmSAR presentation

## SwarmSAR | Comparing learned and scripted patrol

- Multi-drone search and rescue in simulation.
- Graph-attention and multi-head-attention PPO versus tuned lawnmower.
- Legacy FastEnv benchmark and a received-message follow-up.

**Speaker note:** Compare the patrol controllers under explicit sensing and communication assumptions. [Benchmark](../../../results/README.md) · [Follow-up protocol](../../../configs/RETRAIN_PROTOCOL.md)

## The problem | Where should each drone search?

- Cover new ground without duplicating effort.
- Redirect to a cue and request assistance when needed.
- Compare patrols on mission speed and unfinished searches.

**Speaker note:** A tuned coverage path is a serious baseline because it partitions the area before the search starts. [Patrol baselines](../../../swarmsar/agents/baselines.py) · [Mission metrics](../../../swarmsar/env/fast_env.py#L965)

## Mission pipeline | Patrol to confirmation

- A patrol controller selects motion.
- Proxy voice activity, bearing and range guide the approach.
- Scripted logic handles assistance, recovery and battery hand-over.
- A geometric gate marks a rescue in the clear benchmark.

**Speaker note:** The learned component selects patrol commands inside a scripted mission loop. [Mission loop](../../../swarmsar/env/fast_env.py#L322) · [Proxy sensing](../../../configs/RETRAIN_PROTOCOL.md#1-scope)

## FastEnv and Unreal | Benchmark and demonstration

- FastEnv is a headless kinematic simulator for training and paired evaluation.
- FastEnv main, parity and area vary the proxy hearing and victim placement setup.
- Unreal/AirSim illustrates scene placement, camera calls and the scripted workflow.

**Speaker note:** All comparative patrol scores come from FastEnv. [Legacy benchmark](../../../results/README.md) · [FastEnv configs](../../../configs/eval_fair_main.yaml) · [Unreal setup](../../../unreal/SETUP.md)

## Policies and baselines | Matched speed cap

- Learned patrols use graph attention or multi-head attention with PPO.
- Lawnmower tunes lane spacing and speed, and greedy tunes speed, on the same tuning seeds and endpoint.
- Tuned lawnmower, greedy and PPO share a 15 m/s cap. [Tuning script](../../../scripts/tune_baselines.py) · [Published main table](../../../results/tables/fair_main_table.md)
- Star sweep and random remain reference controllers outside that tuning grid.

**Speaker note:** Tune the adaptive baseline parameters by setup and swarm size, and disclose the untuned reference policies. [Tuning grid](../../../scripts/tune_baselines.py) · [Benchmark protocol](../../../results/README.md)

## Evaluation | Paired episodes and planned tests

- Baseline tuning uses seeds 5000–5029. Legacy evaluation uses separate seeds 9000–9029. [Benchmark protocol](../../../results/README.md)
- Average three training checkpoints within each episode seed, yielding 30 paired episodes per legacy comparison. [Benchmark protocol](../../../results/README.md) · [Aggregation code](../../../scripts/make_tables.py#L129)
- Test against lawnmower with paired Wilcoxon tests. Legacy Holm adjustment uses 18 tests per setup. [Benchmark protocol](../../../results/README.md) · [Legacy analysis](../../../scripts/make_tables.py#L136)
- Assign 300 s to unfinished episodes and report their fraction. [Main table](../../../results/tables/fair_main_table.md)

**Speaker note:** Pair on episode seed so repeated evaluation of the same episode across checkpoints does not inflate the sample size. [Aggregation code](../../../scripts/make_tables.py#L129)

## Legacy FastEnv results | Tuned lawnmower versus PPO

- Main, 3 drones: lawnmower was faster than both PPO policies. [Main paired tests](../../../results/tables/fair_main_tests.csv)
- Main, 5 drones: neither difference was statistically significant. [Main paired tests](../../../results/tables/fair_main_tests.csv)
- Main, 10 drones: both PPO policies were faster. [Main paired tests](../../../results/tables/fair_main_tests.csv)
- Parity comparisons were inconclusive. In area, unfinished lawnmower episodes influenced the mean at the largest size. [Parity paired tests](../../../results/tables/fair_parity_tests.csv) · [Area caveat](../../../results/README.md#caveats)

Mean horizon-penalized time in seconds. Parentheses give Holm-adjusted p-values versus tuned lawnmower.

| Setup | Drones | Lawnmower | GNN-PPO | MHA-PPO | Source |
| --- | ---: | ---: | ---: | ---: | --- |
| Main | 3 | 40.6 | 57.9 (0.0002) | 51.3 (0.012) | [Main paired tests](../../../results/tables/fair_main_tests.csv) |
| Main | 5 | 29.0 | 33.6 (0.120) | 33.0 (0.128) | [Main paired tests](../../../results/tables/fair_main_tests.csv) |
| Main | 10 | 22.9 | 18.6 (0.012) | 18.7 (0.008) | [Main paired tests](../../../results/tables/fair_main_tests.csv) |
| Parity | 3 | 22.9 | 22.1 (1.000) | 23.5 (1.000) | [Parity paired tests](../../../results/tables/fair_parity_tests.csv) |
| Parity | 5 | 20.1 | 21.2 (1.000) | 22.3 (1.000) | [Parity paired tests](../../../results/tables/fair_parity_tests.csv) |
| Parity | 10 | 14.7 | 13.5 (1.000) | 13.6 (1.000) | [Parity paired tests](../../../results/tables/fair_parity_tests.csv) |
| Area | 3 | 46.3 | 54.9 (0.215) | 58.0 (0.010) | [Area paired tests](../../../results/tables/fair_area_tests.csv) |
| Area | 5 | 31.0 | 34.2 (0.215) | 34.5 (0.215) | [Area paired tests](../../../results/tables/fair_area_tests.csv) |
| Area | 10 | 42.3 | 19.4 (0.010) | 21.7 (0.215) | [Area paired tests](../../../results/tables/fair_area_tests.csv) |

**Chart description:** Show a grouped dot plot for main with swarm size on the horizontal axis and mean horizon-penalized time on the vertical axis. Use one marker style per method and draw 95% episode-level confidence intervals from the published summary. Use the paired-test table for significance statements. [Main summary](../../../results/tables/fair_main_summary.csv) · [Main paired tests](../../../results/tables/fair_main_tests.csv) · [Figure generator](../../../scripts/make_figures.py)

**Speaker note:** The main ranking changes with size, and the training-size comparison remains inconclusive. The legacy information leaks limit causal interpretation. [Main tests](../../../results/tables/fair_main_tests.csv) · [Information audit](../../review_T3.md)

## Information leak | What received mode changes

- Legacy GNN reads live neighbor features and passes them across graph hops within a step.
- Legacy actors see the global rescued fraction. Scripted help can read live remote state.
- Received mode uses the same age-masked, timestamped payload for both encoders.
- Helpers consult their received tables. Proxy sensing and simulator-assigned victim IDs remain.

**Speaker note:** The correction concerns what messages expose to other drones. The simulator still supplies sensing and training assumptions. [Information audit](../../review_T3.md) · [Received table](../../../swarmsar/env/received.py) · [Protocol](../../../configs/RETRAIN_PROTOCOL.md)

## Received-mode results | TBD

- Held-out horizon-penalized time and unfinished fraction: **TBD**.
- GNN-PPO and MHA-PPO versus retuned lawnmower: **TBD**.
- Pair outcomes by episode and average training seeds within each episode.
- Apply Holm adjustment across the prespecified 18 primary tests. [Amended protocol](../../../configs/RETRAIN_PROTOCOL.md#6-amendments) · [Analysis script](../../../scripts/analyse_final.py)

**Speaker note:** The pilot was used for go/no-go on tuning seeds. This slide is reserved for the final held-out comparison. [Received protocol](../../../configs/RETRAIN_PROTOCOL.md)

## Unreal/AirSim | Scripted mission demonstration

- Place mannequins at sampled locations in the Unreal map.
- Point the camera using the estimated bearing and request a scene frame.
- Confirm by distance rule using simulator victim geometry.
- The trained PPO policies were not run in Unreal.

**Speaker note:** Demonstrate the camera and rescue workflow without reporting detector accuracy or policy transfer. [Unreal setup, sections 8–9](../../../unreal/SETUP.md) · [Mission confirmation](../../../swarmsar/env/disaster_env.py#L533) · [Perception audit](../review_T6.md)

## Limitations and future work

- Legacy access to privileged state prevents an isolated encoder comparison.
- Kinematics, proxy sensing and independent packet loss limit field relevance.
- Test RGB on held-out scenes and count hidden targets in mission recall.
- Check message loss and timing under measured channel conditions.

**Speaker note:** Prioritize the held-out received comparison, scene-level perception checks and independent sensor and radio measurements. [Legacy audit](../../review_T3.md) · [Received protocol](../../../configs/RETRAIN_PROTOCOL.md) · [Perception audit](../review_T6.md)

## Conclusion | Patrol performance depended on the setup

- Main small swarm: tuned lawnmower led.
- Main training size and parity: comparisons were inconclusive.
- Main largest swarm: both PPO policies led under legacy assumptions.
- Received-mode comparison remains **TBD**.

**Speaker note:** The results support keeping a tuned scripted baseline and reporting the assumptions behind every comparison. [Legacy results](../../../results/README.md) · [Received protocol](../../../configs/RETRAIN_PROTOCOL.md)

# Comparing Learned and Scripted Patrol in a Multi-Drone Search-and-Rescue Simulator

## Abstract

A multi-drone search policy must improve on a tuned coverage controller to justify the cost of training it. We compare graph-attention and multi-head-attention PPO with a tuned lawnmower controller in SwarmSAR's FastEnv kinematic simulator. The controllers operate within a scripted rescue loop. Under the legacy information model, the lawnmower had a lower mean horizon-penalized rescue time than either PPO policy at three drones in the main setup. At the five-drone training size the paired tests did not establish a difference, and at ten drones both PPO policies had lower times. In the parity setup, which uses a 60 m simulated hearing radius, the tests found no difference at any tested swarm size. The legacy implementation exposes privileged information to policy and scripted decisions, which limits interpretation of these comparisons. Results under the received-message protocol and in Unreal are TBD. [Legacy results and information audit](../../../results/README.md) · [Parity configuration](../../../configs/eval_fair_parity.yaml) · [Received-message protocol](../../../configs/RETRAIN_PROTOCOL.md)

## Introduction

A drone team must allocate time between covering ground and responding to possible victims. A learned patrol controller can adapt its route to the state it observes. A lawnmower controller offers a simpler alternative, but its performance depends on how its lanes and speed are chosen. We ask when the learned controllers improve the time score of the simulated mission relative to a lawnmower tuned under the same speed cap. We vary team size and victim placement or sensor settings because a conclusion under one configuration may disappear under another. [Legacy results protocol](../../../results/README.md)

We contribute a comparison against separately tuned baselines, a paired episode analysis that retains incomplete missions, and an account of the information shortcuts that constrain each conclusion. The project audit found no reproducible provenance for the earlier manuscript results. The empirical claims here come from the current logged legacy benchmark and its published tables. [Historical audit](../../../PAPER_VS_CODE.md) · [Legacy results protocol](../../../results/README.md) · [Independent audit](../../review_T3.md)

## Related work

Coverage planning provides an explicit patrol route and a way to distribute work across robots. A lawnmower patrol is a practical reference when search areas can be partitioned and coverage speed and lane spacing can be tuned. [citation needed: deterministic coverage paths and multi-robot area partitioning]

Multi-agent reinforcement learning can use centralized information during training and deploy a separate actor at each robot. Graph attention offers a way to aggregate neighboring observations, and multi-head attention offers another way to combine neighbor inputs. A comparison between these architectures requires a clear account of the payload available to each actor and the timing of its delivery. [citation needed: PPO and centralized training with decentralized execution] [citation needed: graph attention and multi-head attention for multi-robot coordination]

Simulation allows the same episodes to be presented to different controllers. Its conclusions depend on how sensing, communication, and vehicle dynamics are represented. We describe these assumptions alongside the mission scores and account separately for failures in rendered-scene measurement. [citation needed: simulation benchmarks and simulator-to-field transfer]

## Method

**FastEnv, legacy.** Drones follow kinematic point-mass dynamics. The comparison includes tuned lawnmower and greedy controllers, a scripted star sweep, random actions, and PPO patrol policies with graph attention (GNN-PPO) or multi-head attention (MHA-PPO). A proxy audio model generates a voice-activity cue and noisy bearing and range from simulated victims. Scripted logic directs the response and confirms a victim within a 10 m geometric gate. The outcome measures patrol in that mission loop. [Legacy results protocol](../../../results/README.md) · [Independent audit, finding 7](../../review_T3.md)

The legacy GNN accesses neighbors' current features through the graph and can propagate information across several graph hops in a single step. Actors also receive the true global rescued fraction. Scripted helper selection and battery hand-over consult current remote state. These shortcuts make actor observations and coordination more informative than the packet channel alone. The no-communication variant removes learned messages together with rescue broadcasts, map sharing, and battery hand-overs, so its results concern the combined change. [Legacy information audit](../../../results/README.md) · [Independent audit, findings 1, 2 and 8](../../review_T3.md)

**FastEnv, received.** The subsequent protocol specifies timestamped messages and a common received-neighbor payload for both encoders. Helper selection and hand-over use received state. The protocol retains proxy sensing and perfectly merges duplicate rescue events using simulated victim identity. Its pilot uses a Bernoulli loss model and linear energy accounting. It selects the reward using MHA and reuses that choice for GNN, a design asymmetry relevant to any later comparison. The held-out results are TBD. [Received-message protocol and amendments](../../../configs/RETRAIN_PROTOCOL.md)

## Experimental setup

**FastEnv, legacy.** The main setup places five victims in a 10–135 m annulus with uniform sampling in radius and a 25 m proxy hearing radius. The parity setup uses three victims, a 20–120 m annulus and a 60 m hearing radius. The area setup uses the main settings with uniform sampling over annulus area. Uniform-in-radius sampling puts more probability per unit area near the center. Policies train on main with five drones. Tests at other swarm sizes and in parity and area use the resulting policies as transfer evaluations. [Main configuration](../../../configs/eval_fair_main.yaml) · [Parity configuration](../../../configs/eval_fair_parity.yaml) · [Area configuration](../../../configs/eval_fair_area.yaml) · [Legacy results protocol](../../../results/README.md)

Lawnmower lane spacing and speed, and greedy speed, were tuned by setup and swarm size on seeds 5000–5029 across 333 settings. Those controllers and PPO share a 15 m/s speed cap. The untuned star sweep targets 12 m/s. The main setting was selected using baseline runs on seeds 1000–1007 before PPO training. The documented legacy held-out evaluation uses seeds 9000–9029 and averages three training seeds within each paired episode, leaving 30 observations per method, size and setup. [Legacy results protocol](../../../results/README.md) · [Tuned baseline parameters](../../../configs/baseline_params.yaml) · [Main table notes](../../../results/tables/fair_main_table.md)

The primary score is horizon-penalized time. Completed episodes contribute the time to the final rescue, and unfinished episodes contribute the 300 s horizon. We report the unfinished fraction where it changes the interpretation and retain those episodes in the primary comparison. The published comparisons use paired Wilcoxon tests against lawnmower with Holm adjustment over 18 tests in each setup. The table column named “First response” measures detection-to-confirmation time for rescued victims with a recorded voice-activity trigger. Its denominator excludes failures and the eligible counts are TBD. [Legacy results protocol](../../../results/README.md) · [Independent audit, findings 4 and 5](../../review_T3.md)

## Results

### FastEnv, legacy

Mean horizon-penalized time in seconds. Parentheses give Holm-adjusted p-values for comparisons with the tuned lawnmower within the setup. The table describes the legacy implementation with privileged information available through the paths described in Method. [Legacy information audit](../../../results/README.md)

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

In main, lawnmower was faster than either learned policy at three drones. Both comparisons were inconclusive at the five-drone training size, with lawnmower ahead on the mean. At ten drones both PPO policies had lower scores. No parity comparison reached significance. Because parity changes the victim count and placement bounds as well as the acoustic radius, it does not isolate the effect of the hearing setting. [Main tests](../../../results/tables/fair_main_tests.csv) · [Parity tests](../../../results/tables/fair_parity_tests.csv) · [Main configuration](../../../configs/eval_fair_main.yaml) · [Parity configuration](../../../configs/eval_fair_parity.yaml)

In area, MHA-PPO was slower than lawnmower at three drones. At ten drones GNN-PPO had a lower score than lawnmower. Two of the 30 lawnmower episodes remained unfinished and each contributed 300 s. The lawnmower median was 23.7 s and its completion-only mean was 23.9 s, both post hoc descriptions. In the primary score the two failures remain part of controller performance. The benchmark did not plan a direct statistical comparison between PPO encoders. [Area tests](../../../results/tables/fair_area_tests.csv) · [Legacy results caveats](../../../results/README.md)

### FastEnv, received and Unreal

**FastEnv, received.** Held-out mission scores, unfinished fractions and paired tests are TBD. The protocol uses the pilot to select settings and make a training decision. [Received-message protocol](../../../configs/RETRAIN_PROTOCOL.md)

**Unreal, legacy perception and mission paths.** Post-fix RGB results, forest and night comparisons, and learned patrol mission scores are TBD. An early RGB diagnostic documented poor YOLO matches with the cause unresolved. Mannequin appearance, viewpoint, scale and exposure were not isolated. Pre-fix frames are excluded because untagged occluders could leave a victim visible in segmentation and infrared. The infrared brightness depends on the segmentation ID assigned to the object, so it supplies no independent measure of thermal detector performance. Fog visibility calibration failed. A restricted contrast check has a prespecified acceptance rule and its result is TBD. [Unreal setup, section 11](../../../unreal/SETUP.md#11-disaster-scenarios-configsscenariosyaml---not-ready-for-the-paper) · [Scenario rules](../../../configs/SCENARIOS.md) · [Perception audit](../review_T6.md)

## Limitations and reproducibility

The strongest limitation is the access to privileged state in the legacy comparison. The available payload differs by encoder, scripted decisions can access current remote state, and overlapping coverage during training is credited by drone index. The logged evidence supports a comparison of implemented patrols within FastEnv. Whether the patterns persist with only received messages, or with different rewards, sensing or dynamics, is TBD. Results at transfer sizes and setups depend on the specific training configuration and evaluated checkpoint ensemble. [Legacy information audit](../../../results/README.md) · [Independent audit, findings 1, 2, 8 and 9](../../review_T3.md)

The time score combines delays and failures, and the conditional latency only describes eligible rescues. The mean and paired tests do not establish equivalence where differences are inconclusive. Independent sensing accuracy, in-field performance and physical energy use are outside the evidence from these tables. In Unreal, the live mission confirmation path also uses simulator geometry. Any future RGB calibration should hold out entire scenes, account for hidden victims in the mission endpoint and audit alignment between rendered images and references. The audio evaluator and fitter use incompatible CSV contracts in the reviewed path, and bearing-only intersections require tests for degenerate geometry. [Legacy results protocol](../../../results/README.md) · [Perception audit, findings 1, 3, 4, 5 and 8](../review_T6.md)

The published legacy tables were generated from episode logs by the repository's results scripts. The archived episode logs, the generator revision and the Python dependency versions determine reproduction. Exact artifact hashes and an independent rebuild check are TBD. [Legacy results README](../../../results/README.md) · [Results pipeline](../../../scripts/make_results.ps1) · [Table generator](../../../scripts/make_tables.py)

## Conclusion

The choice of patrol controller mattered differently across FastEnv's legacy setups. Tuned lawnmower was faster at the smallest main swarm size, the paired tests were inconclusive at the training size, and both PPO policies scored lower times at the largest main size. The parity comparisons remained inconclusive across sizes. These findings support treating swarm size and simulated sensing and placement as part of the comparison. The held-out received-message and Unreal results remain TBD. [Legacy results](../../../results/README.md) · [Received-message protocol](../../../configs/RETRAIN_PROTOCOL.md) · [Unreal setup](../../../unreal/SETUP.md)

# Conference paper outline

**Working title:** Comparing Learned and Scripted Patrol in a Multi-Drone Search-and-Rescue Simulator

## Abstract

- Ask how learned patrol and tuned scripted coverage compare when they share a scripted mission response. [Results protocol](../../../results/README.md)
- **FastEnv · legacy:** The tuned lawnmower had a lower mean horizon-penalized time than either PPO comparator at the small main-setup swarm size. [Main table](../../../results/tables/fair_main_table.md)
- **FastEnv · legacy:** Neither PPO comparator differed significantly from the tuned lawnmower at the training swarm size in the main setup. [Main tests](../../../results/tables/fair_main_tests.csv)
- **FastEnv · legacy:** The original acoustic setting produced no significant PPO-versus-lawnmower difference at any tested size. [Parity tests](../../../results/tables/fair_parity_tests.csv)
- Scope the contribution to the patrol benchmark, comparisons against a tuned baseline, and a record of simulator assumptions and measurement failures. [Results notes](../../../results/README.md) · [T3](../../review_T3.md) · [T6](../review_T6.md)

## Introduction and related work

- Frame the decision as whether a learned patrol is worth its training and assumptions relative to a tuned coverage controller. [Results notes](../../../results/README.md)
- Describe the earlier papers as motivation for a source-backed evaluation and exclude their reported performance and unsupported implementation claims. [Historical audit](../../../PAPER_VS_CODE.md)
- [citation needed: deterministic coverage paths in multi-robot search]
- [citation needed: multi-agent PPO and centralized training with decentralized execution]
- [citation needed: simulation benchmarks and limits of simulator-to-field transfer]

## Methods and benchmark

- **FastEnv · legacy:** The point-mass environment compares patrol actions from tuned lawnmower and greedy controllers, star sweep, random actions, and PPO policies with graph or multi-head attention. [Main table](../../../results/tables/fair_main_table.md) · [Results protocol](../../../results/README.md)
- **FastEnv · legacy:** Simulated audio gates the response, and a scripted geometric confirmation rule and scripted allocation complete the simulated mission. [T3, findings 7–8](../../review_T3.md)
- **FastEnv · legacy:** Main and parity sample uniformly in radius, which puts more probability per unit area near the center. Area samples uniformly over the annulus. [Results notes](../../../results/README.md)
- **FastEnv · legacy:** Legacy policies trained at 5 drones in main. Evaluations at 3 and 10 drones, plus parity and area, are transfer tests. [Results protocol](../../../results/README.md)
- **FastEnv · legacy:** The tuning grid tested 333 settings across setups and swarm sizes on a separate seed set. Speed tuning was capped at 15 m/s. [Results protocol](../../../results/README.md)
- **FastEnv · legacy:** The paired episode is the analysis unit. There are 30 episodes per method, swarm size and setup, with 3 training seeds averaged within each episode. [Results protocol](../../../results/README.md)
- **FastEnv · legacy:** Use paired Wilcoxon tests against tuned lawnmower with Holm adjustment across 18 tests within each setup. [Results protocol](../../../results/README.md)
- **FastEnv · legacy:** Primary endpoint is mean horizon-penalized time. Unfinished episodes contribute 300 s and have a separate unfinished fraction. [Results notes](../../../results/README.md)
- **FastEnv · legacy:** The table's existing “first response” column measures detection-to-confirmation among rescued victims with a recorded first VAD. Present it as conditional and provide the eligible count when regenerating the table. [Results notes](../../../results/README.md) · [T3, findings 4–5](../../review_T3.md)

## Results

### Patrol under the legacy information model

**FastEnv · legacy throughout this table.** Open information leaks include full current neighbor features in the GNN, multiple graph hops within a step, a global rescued fraction in policy inputs, and true remote state in scripted assistance. Interpret the comparisons within that implementation. The reported tests compare each policy to tuned lawnmower. [Results notes](../../../results/README.md) · [T3, findings 1, 2, 8](../../review_T3.md)

Each value is the reported mean horizon-penalized time in seconds, with the reported Holm-adjusted p-value versus lawnmower in parentheses. [Results summary](../../../results/README.md)

| Setup | Drones | Lawnmower | GNN-PPO | MHA-PPO | Source |
| --- | ---: | ---: | ---: | ---: | --- |
| Main | 3 | 40.6 | 57.9 (0.0002) | 51.3 (0.012) | [Summary, main rows](../../../results/README.md) · [Main tests](../../../results/tables/fair_main_tests.csv) |
| Main | 5 | 29.0 | 33.6 (0.12) | 33.0 (0.13) | [Summary, main rows](../../../results/README.md) · [Main tests](../../../results/tables/fair_main_tests.csv) |
| Main | 10 | 22.9 | 18.6 (0.012) | 18.7 (0.008) | [Summary, main rows](../../../results/README.md) · [Main tests](../../../results/tables/fair_main_tests.csv) |
| Parity | 3 | 22.9 | 22.1 (1.0) | 23.5 (1.0) | [Summary, parity row](../../../results/README.md) · [Parity tests](../../../results/tables/fair_parity_tests.csv) |
| Parity | 5 | 20.1 | 21.2 (1.0) | 22.3 (1.0) | [Summary, parity row](../../../results/README.md) · [Parity tests](../../../results/tables/fair_parity_tests.csv) |
| Parity | 10 | 14.7 | 13.5 (1.0) | 13.6 (1.0) | [Summary, parity row](../../../results/README.md) · [Parity tests](../../../results/tables/fair_parity_tests.csv) |
| Area | 3 | 46.3 | 54.9 (0.22) | 58.0 (0.010) | [Summary, area rows](../../../results/README.md) · [Area tests](../../../results/tables/fair_area_tests.csv) |
| Area | 5 | 31.0 | 34.2 (0.22) | 34.5 (0.22) | [Summary, area rows](../../../results/README.md) · [Area tests](../../../results/tables/fair_area_tests.csv) |
| Area | 10 | 42.3 | 19.4 (0.010) | 21.7 (0.22) | [Summary, area rows](../../../results/README.md) · [Area tests](../../../results/tables/fair_area_tests.csv) |

- **FastEnv · legacy:** In main, tuned lawnmower was faster at 3 drones, while neither difference was significant at 5 drones. The latter is an inconclusive comparison, with no equivalence test. [Main table](../../../results/tables/fair_main_table.md) · [Main tests](../../../results/tables/fair_main_tests.csv)
- **FastEnv · legacy:** In parity, the configured hearing radius is 60 m and the adjusted p-values for both PPO comparisons are 1.0 at each tested size. [T3, finding 7](../../review_T3.md) · [Parity tests](../../../results/tables/fair_parity_tests.csv)
- **FastEnv · legacy:** In the 10-drone area setup, 2 of 30 lawnmower episodes were unfinished and contributed 300 s each to the mean. Keep both failures in the primary endpoint and identify any median or failure-excluded view as post hoc. [Results notes](../../../results/README.md)
- **FastEnv · legacy:** The communication-off variant also removes helper broadcasts, map sharing and hand-overs. It offers no isolated effect estimate for policy communication. [Results notes](../../../results/README.md) · [T3, finding 2](../../review_T3.md)
- **FastEnv · legacy:** There was no planned direct GNN-PPO versus MHA-PPO comparison. Holm-adjusted p-values against lawnmower cannot establish a difference between the encoders. [Results notes](../../../results/README.md)

### Perception and scenario evidence

- **Unreal · legacy (offline RGB):** A provisional early check found very few or no mannequin matches. Its cause was unresolved, and the pre-fix frames are excluded. Post-fix scene-held-out RGB metrics: **TBD**. [Unreal setup, section 11](../../../unreal/SETUP.md) · [T6, findings 3 and 5](../review_T6.md)
- **Unreal · legacy (rendered scenes):** The documented post-fix clear capture contains 336 frames from 48 scenes at 7 distances. These are capture counts, and the scene is the independent unit. [Unreal setup, section 11](../../../unreal/SETUP.md)
- **Unreal · legacy (rendered scenes):** Fog has no accepted visibility calibration. The proposed contrast check is pending, with measured contrast and pass/fail **TBD**. [Scenario rules](../../../configs/SCENARIOS.md) · [Unreal setup, section 11](../../../unreal/SETUP.md)
- **Unreal · legacy (IR proxy):** Infrared brightness is generated from segmentation IDs selected for victims and hot spots. Treat the image as a simulated ID-visibility proxy and omit thermal performance metrics. [Scenario rules](../../../configs/SCENARIOS.md) · [T6, finding 2](../review_T6.md)
- **Unreal · legacy (mission):** The current confirmation path uses a geometric oracle. Results from learned patrol evaluation in Unreal: **TBD**. [T6, finding 1](../review_T6.md) · [Results notes](../../../results/README.md)

### Received-information protocol

- **FastEnv · received (planned):** Both encoders can read the same received neighbor payloads and their age. Assistance is specified to consult received state. The simulator still supplies proxy sensing and merges rescue events using true victim identity. [Retraining protocol, scope, information model and amendments](../../../configs/RETRAIN_PROTOCOL.md)
- **FastEnv · received (planned):** The pilot uses the simple Bernoulli table and linear energy model. The staged burst-loss channel and Shepherd model have no measured mission result here. [Retraining protocol, amendments](../../../configs/RETRAIN_PROTOCOL.md) · [T5 source](../swarmsar/energy/shepherd.py)
- **FastEnv · received (planned):** Describe the pilot as a tuning and go/no-go exercise. Final held-out comparisons and unfinished fractions: **TBD**. [Retraining protocol, pilot and stop rule](../../../configs/RETRAIN_PROTOCOL.md)

## Discussion and limitations

- The benchmark estimates patrol behavior under a shared scripted rescue loop, point-mass dynamics and sensor proxies. External validity for pilots, real drones, disaster terrain, sound propagation and search-and-rescue outcomes is unmeasured. [Results notes](../../../results/README.md) · [T6, findings 1 and 7](../review_T6.md)
- The legacy held-out episode set supports comparisons within its simulator. The main setting was chosen using earlier baseline runs, while the other tested sizes and sampling distributions are transfer cases. Draw conclusions per setup. [Results notes](../../../results/README.md) · [T3, finding 7](../../review_T3.md)
- Legacy outcome differences may reflect asymmetric policy inputs, shared privileged mission logic and drone-index-dependent reward credit. The effect of removing those shortcuts is **TBD**. [Results notes](../../../results/README.md) · [T3, findings 1, 2, 8 and 9](../../review_T3.md)
- The received protocol chooses the reward on MHA, then reuses it for GNN. The comparison studies encoders on a common payload interface and makes no claim about multi-hop graph communication. Declare the protocol's pre-pilot smoke deviation and perfect duplicate association assumption. [Retraining protocol, amendments](../../../configs/RETRAIN_PROTOCOL.md)
- Horizon penalties couple failure frequency to completion speed, training-seed averaging limits the inference to the evaluated checkpoint ensemble, and conditional latency leaves out failed cases. Report per-training-seed variation and unfinished fraction alongside the paired estimates. [Results notes](../../../results/README.md) · [T3, findings 3–5](../../review_T3.md)
- The RGB reference depends on label alignment, scene-level independence and visible-pixel eligibility. The audio fit currently expects a different CSV schema from the evaluator. Independent sensor calibration and localization accuracy are **TBD**. [T6, findings 3–8 and live checks](../review_T6.md)
- **Unreal · legacy:** Pre-fix segmentation and IR captures are excluded because untagged geometry could fail to occlude the victim in those rendering modes. Lighting changes also limit comparison across builds. [Unreal setup, section 11](../../../unreal/SETUP.md) · [Scenario rules](../../../configs/SCENARIOS.md)

## Reproducibility and exhibits

- Rebuild the legacy tables from the logged episode inputs with the documented results script. Pin the code, configuration, checkpoint identifiers, seed policy and metric implementation. Exact artifact hashes and an independent rebuild check: **TBD**. [Results notes](../../../results/README.md)
- Table 1: legacy benchmark settings and available information per method. [Results notes](../../../results/README.md) · [T3](../../review_T3.md)
- Figure 1: paired legacy horizon-penalized time differences versus lawnmower, grouped by setup, alongside unfinished fractions. Figure production: **TBD**. [Main table](../../../results/tables/fair_main_table.md) · [Parity table](../../../results/tables/fair_parity_table.md) · [Area table](../../../results/tables/fair_area_table.md)
- Appendix: failure handling, tuning grid, scene exclusion rules, source-backed provenance, and the received-mode protocol and amendments. [Results notes](../../../results/README.md) · [Scenario rules](../../../configs/SCENARIOS.md) · [Retraining protocol](../../../configs/RETRAIN_PROTOCOL.md)

## Conclusion

- **FastEnv · legacy:** The relative performance of the patrol controllers varied with swarm size and setup under the legacy assumptions. [Results summary](../../../results/README.md)
- **FastEnv · received:** The corresponding held-out comparison is **TBD**. [Retraining protocol](../../../configs/RETRAIN_PROTOCOL.md)

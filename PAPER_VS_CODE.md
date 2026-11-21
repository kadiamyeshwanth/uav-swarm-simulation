# Papers vs Code — SwarmSAR

> Compared: `Yeshwanth_S20230010111_conference.pdf` (8 pages, "C") and `Yeshwanth_S20230010111_journal.pdf` (14 pages, "J") against the code in this repository, 2026-11-21.
> Text was extracted with `pypdf`. Code claims were checked by reading the source, the logs, the checkpoints and `results/`.
> Legend: ✅ in the code · 🟡 partly / different · ❌ not in the code at all · ⚠️ the paper number cannot have come from this code

---

## 1. Bottom line

1. **No result number in either paper comes from this code.** No script in the repo runs an evaluation, a baseline, an ablation, a sensitivity sweep, a latency benchmark or a statistical test. Searching the repo for the headline numbers (91.2, 84.7, 97.6, …) finds nothing that produced them.
2. **The paper numbers also do not match the fake benchmark** in `scripts/generate_analysis_data.py`. That script uses different baselines (lawnmower, independent PPO, GNN vision-only) and different numbers. So the paper tables were not made from that script either. They have **no source anywhere in the project**.
3. **The data that does exist contradicts the papers.**
   - Real training logs (`results/training_metrics.csv`, `logs/training_log_*.txt`): coverage about **8–11%**, **0 rescues** in every logged episode.
   - The conference paper's own Fig. 2 (a real dashboard screenshot) shows **coverage 16.9%** at step 322. The paper claims 84.7% coverage at 500 steps.
   - All 25 rescue packages in `results/rescue_packages/` are from **episode 0** of separate demo runs. No 10- or 30-episode evaluation was ever recorded.
4. **Some reported statistics are mathematically impossible** (see §4). For example, a per-episode rescue rate with 3 victims can only be 0, 33, 67 or 100%, so "91.2% ± 2.8%" over 10 episodes cannot happen.
5. **Most journal-only modules don't exist at all:** EKF, thermal, optical flow, Wiener deblurring, Shepherd battery, Gilbert-Elliott channel, the VisDrone/HERIDAL evaluation and the statistical tests. There is no code for any of them.
6. **The parts that do exist are mostly scripted rules or formulas.** Navigation is a hand-coded star sweep. The GNN-PPO agent never trained. Audio and YOLO are distance-based formulas.

---

## 2. Claim-by-claim: method and architecture

| # | Paper claim | Where | Code reality | Status |
|---|---|---|---|---|
| 1 | 5 UAVs in AirSim, UE4, LandscapeMountains | C, J | Yes: 5 SimpleFlight drones in the live `settings.json` | ✅ |
| 2 | Operational area ≈ 500 × 500 m | C, J | Patrol radius 140 m. The coverage grid is 150 × 2 m = 300 m. The dashboard map in C Fig. 2 is 320 × 320 m. | 🟡 |
| 3 | Three survivor **mannequins** placed in the map | C, J | Victims are only `simPlotPoints` markers. `vision/yolo_detector.py` itself says there is no human model in the map. | ❌ |
| 4 | Victims randomised per episode | C, J | Yes, in `DisasterEnv.reset()` | ✅ |
| 5 | Shared **GNN-PPO policy produces velocity and yaw commands** each step | C, J | Patrol, audio homing, rerouting and delegation are hand-coded in `envs/disaster_env.py`. The policy only adds up to ±3 m/s drift and yaw rate during patrol. | ❌ |
| 6 | Node features sᵢ = [position, velocity, battery, rescue flag] | C, J | `_build_graph()` sets `x = torch.zeros(N, obs_dim)`, so every node feature is zero (`models/unified_gnn_ppo_agent.py:378`) | ❌ |
| 7 | GAT with **3** message-passing layers | C, J | `GNNCommunicationLayer` has **2** GATConv layers (`gat1`, `gat2`) | 🟡 |
| 8 | Edges within 300 m comm radius | C, J | Yes, `communication_range=300.0` | ✅ |
| 9 | Trained with PPO, clip 0.2, entropy 0.01 | J | `UnifiedGNNPPOAgent.update()` has **no loss, no backward pass, no optimizer step**. It only prints "Computing policy gradient…" (line 464). Clip 0.2 and entropy 0.01 exist only in `SwarmPPOAgent` (`mha_gnn_policy.py`), which is not the GNN. | ❌ |
| 10 | CTDE: global critic on the full joint state | C, J | The critic is a plain MLP on one drone's own observation. There is no joint-state critic. | ❌ |
| 11 | Reward = λc·ΔCoverage − λe·0.005‖v‖² + λr·rescue − λk·collision, λ = 1.0, 0.5, 200, 100 | C, J | Code reward = `(50 − dist_to_nearest_victim)·0.1` − 0.005·speed² − 5 altitude penalty + 200 rescue − 100 collision. **There is no coverage term.** The distance term uses the true victim position. The altitude penalty fires every step (cruise altitude is −25 m, the allowed band is [−15, −2]). | 🟡 |
| 12 | Trained 50 episodes with **Ray RLlib, 4 parallel workers** | C, J | The RLlib path is broken (`rllib_gnn.py` has an ImportError; `DisasterEnv` is not an RLlib env). `train.py` uses `num_env_runners=0`. The only real training is `train_mha.py` (custom loop, not RLlib, not the GNN), run up to about 70 episodes. | ❌ |
| 13 | Training convergence curve, reward 20 → 110 over 50 episodes | J Fig. 5 | The GNN agent never trained: `gnn_*_ep_5.pth` and `gnn_*_ep_100.pth` have identical weights. The real `SwarmPPOAgent` logs show rewards around 650–900 and no clear upward trend. | ⚠️ |
| 14 | Battery: Δb = 0.01 + 0.003·min(\|vx\|+\|vy\|, 10) | C | Exactly this, `envs/disaster_env.py:403-404` | ✅ |
| 15 | Delegation: b < 20% → hover; nearest drone with b > 40% covers | C, J | Yes, `_check_battery_delegation()` | ✅ |
| 16 | 4-channel square array, 10 cm, 16 kHz | J | These constants are in `audio/audio_module.py`, but no audio signal is ever generated or sampled | 🟡 |
| 17 | GHDSS with cross-correlation matrix and decorrelation filter (Eq. 5/3) | C, J | GHDSS is "subtract N(12, 1.5²) dB from a modelled noise power". There are no signals and no correlation matrix. (J Eq. 4 actually describes the code honestly.) | 🟡 C ❌ / J 🟡 |
| 18 | MUSIC spatial spectrum with noise subspace and steering vector (Eq. 6/5) | C, J | DoA = **true bearing + Gaussian noise** scaled by SNR. No covariance matrix, no eigen-decomposition, no spectrum. | ❌ |
| 19 | DoA noise σ scales with SNR (J Eq. 6) | J | Yes, this matches the code's noise formula | ✅ (as a formula) |
| 20 | VAD: E > 1e-4 ∧ SNR > 3 dB | J | Yes, these thresholds are in the code (applied to modelled numbers) | ✅ (as a formula) |
| 21 | VAD uses spectral centroid in the 300–3400 Hz band | C | No spectrum exists, so there is no spectral centroid | ❌ |
| 22 | Audio "implemented in Python with NumPy and **SciPy**" | C, J | SciPy is not imported anywhere | ❌ |
| 23 | Gimbal turns the camera to the DoA bearing | C, J | Yes, the camera pose is set toward the DoA in `_attempt_visual_confirmation` | ✅ |
| 24 | **YOLOv3 (COCO) inference** on the live frame, ≈6 ms GPU FP16 | C, J | The env uses `vision/yolo_detector.py`: confidence = 0.99 / 0.85 / 0.60 / 0.10 **based on distance only**. Real YOLO (`models/yolo_real.py`, `yolov3u.pt`) is loaded by `run_production.py` but never called by the env. The installed torch is CPU-only. | ❌ |
| 25 | Confirmed ⇔ P(person) > 0.85 ∧ VAD | C, J | Confirmed if the distance-based "confidence" ≥ 0.85, i.e. the drone is within about 10 m | 🟡 |
| 26 | Rescue package (coordinates + image + audio) **sent to base station via the GNN graph** | C, J | The package is written to disk and appended to `base_station_log.jsonl`. Nothing goes through the GNN. There is also a bug where the wrong victim's coordinates can be stored (handoff §7 #1). | 🟡 |
| 27 | Algorithm 1: reroute the 2 nearest agents with **b > 40% and within 300 m** | C, J | `_reroute_nearby_drones()` takes the 2 nearest drones that aren't busy or delegated. **There is no battery > 40% check and no 300 m check.** | 🟡 |
| 28 | Rescue event "broadcast through the GNN graph" | C, J | It is a Python dict update (`reroute_targets`), not a message over the GNN | ❌ |
| 29 | Victim GPS estimated from DoA plus altitude/heading | C, J | The estimate uses the **true** distance to the victim (`dist_surv`): ground truth leaks in | 🟡 |
| 30 | Hardware layer: same code runs on AirSim or Pixhawk MAVLink | C, J | `pixhawk_backend.py` is a stub (every method returns False/None). The env talks to AirSim directly and never uses the backend layer. | ❌ |
| 31 | Downward LiDAR for terrain following | J | Code exists, but the live AirSim settings have **no LiDAR**, so it never activates | 🟡 |
| 32 | Collision avoidance by GNN-PPO | C | Separation is a hand-coded rule (14 m). On collision the drone is teleported and the episode ends for everyone. | ❌ |
| 33 | Episode length | C: 500, J: 1500 | Code: `max_steps = 1500` | J ✅ / C 🟡 |

### Journal-only modules

| Paper claim (J) | Code | Status |
|---|---|---|
| EKF fusing GPS + IMU + MUSIC DoA, 6-state, 20 Hz (§V, Table II, Fig. 2) | No Kalman/EKF code anywhere | ❌ |
| Non-linear Shepherd battery model, LiPo 4S 5000 mAh, payload current, hover power (§VI, Fig. 3, Table XVII) | No Shepherd model. The code uses the linear model from C. | ❌ |
| Simulated LWIR thermal detector, ΔT > 3.5 °C (§IV-D, Tables III, IV, IX) | No thermal code | ❌ |
| Lucas-Kanade optical flow, motion-saliency masking (§IV-E) | No optical-flow code (and no OpenCV use) | ❌ |
| Wiener deconvolution blur compensation (Eq. 8, mAP 71.4→84.2) | None | ❌ |
| Variable lighting / fog / smoke conditions (§VII-A, B) | No weather or lighting control in the code (no `simSetWeatherParameter`, no time-of-day) | ❌ |
| Sensor-noise injection experiments (Table V) | None | ❌ |
| Gilbert-Elliott packet loss and delay (Table VI) | None. Communication is perfect and instant. | ❌ |
| VisDrone2021 / HERIDAL evaluation, fine-tuning YOLOv3 for 30 epochs (Table VII) | No dataset loaders, no fine-tuning script, no weights from fine-tuning | ❌ |
| t-tests and Wilcoxon tests over 30 runs (§XI) | No statistics code (no SciPy) | ❌ |
| Scalability to 7 and 10 UAVs (Table XV) | AirSim settings and the env are fixed at 5 drones | ❌ |
| Jetson Xavier NX / Pixhawk 4 / PX4 v1.13 HITL configuration | Pixhawk backend is a stub; no Jetson code | ❌ |

---

## 3. Claim-by-claim: results

None of these have a script, a log or data behind them in the project.

| Table / figure | Claim | What the project actually shows | Status |
|---|---|---|---|
| C Table II / J Table VIII | Latency per stage, 45 / 40 FPS on GPU FP16 | No timing code. The env sleeps 0.05 s per step. Torch is CPU-only. YOLO isn't run. | ⚠️ |
| C Table III / J Table IX | YOLO precision 88.6, recall 84.3, mAP 87.2, … | YOLO is never run. Confidence is a distance formula, so precision/recall/mAP cannot be computed. | ⚠️ |
| C Table IV / J Table X | Rescue 91.2%, coverage 84.7%, collision avoidance 97.6%, energy saving 19.3%, 1.8 delegations, DoA error 6.7° | Training logs: 0 rescues, about 9% coverage. Demo screenshot: 16.9% coverage. No "naive always-on" baseline exists. Delegation can't happen (see §4). | ⚠️ |
| C Table V / J Table XII | Ablations (audio-only, vision-only, no GNN, no PPO, …) | None of these variants exist as switchable configs | ⚠️ |
| C Table VI / J Table XIII | Baselines: Single UAV + A*, random, vision-only, centralised, thermal-only | No A*, no centralised controller, no random-patrol runner, no thermal. (A lawnmower exists in `scripts/demo.py` but isn't a paper baseline.) | ⚠️ |
| C Tables VII–IX / J Tables XIV–XVI | Swarm size 3/5/7/10, noise 40–80 dB SPL, survivors 1–7 | Swarm size is fixed at 5. The audio model has no dB SPL input. The survivor count was never varied. | ⚠️ |
| J Table II, Fig. 2 | EKF RMS errors 4.7 / 3.8 / 8.3 / 2.8 / 2.1 m | No EKF | ⚠️ |
| J Tables III, IV, V, VI, VII | Lighting, fog, sensor noise, packet loss, datasets | None of these features exist | ⚠️ |
| C, J "93.3% audio-visual fusion accuracy" | Presented as the system's result | This is the number from the **cited** paper (Sasaki / Yamazaki et al. [11]). The paper says "consistent with", but the abstract presents it as SwarmSAR's own result. The repo only hardcodes it as a UI label (`simulation/2d_web/gen_html.py:260`). | ⚠️ |

---

## 4. Internal problems in the papers themselves

These are visible to a reviewer even without the code.

1. **Impossible standard deviations.**
   - With 3 victims, a per-episode rescue rate can only be 0, 33.3, 66.7 or 100%.
   - A mean of 91.2% means about 26% of episodes rescued 2/3 and the rest 3/3. The std is then about 33.3·√(0.264·0.736) ≈ **14.7%**, not 2.8%.
   - With 1 survivor (Table IX/XVI) every episode is 0 or 100%. A mean of 96.8% gives std ≈ **17.6%**, not 1.6%.
2. **Delegation is impossible with the paper's own battery model.**
   - At most 0.04% drain per step, so going from 100% to 20% takes at least **2000 steps**.
   - Episodes are 500 steps (C) or 1500 steps (J), so "1.8 delegation events per episode" cannot happen. The code starts every drone at 100%.
3. **The t-test arithmetic is wrong.** J Eq. 21: (91.2 − 84.6) / √(2.8²/30 + 3.2²/30) = 6.6 / 0.776 = **8.50**, not 9.24.
4. **The same numbers appear under different setups.**
   - C: 10 episodes, 500 steps. J: 30 episodes, 1500 steps.
   - Yet rescue 91.2 ± 2.8, coverage 84.7 ± 3.2, response 12.4 ± 1.7, collision 97.6 ± 1.1 and energy 19.3 ± 2.6 are **identical to the decimal**.
   - The ablation is "5 episodes each" in C and "10 episodes each" in J, again with identical numbers.
   - Tripling the episode length should change coverage.
5. **The journal contradicts itself on hover reserve.** §VI-C says the 20% threshold leaves "≈6.7 min" of hover. §XIV-D says "≈4.4 min".
6. **The battery numbers don't match each other.** 148 W hover on a 74 Wh pack (5000 mAh × 14.8 V) is about 30 min, or about 0.0028%/step at 20 Hz, not 0.01%/step. Table XVII gives a different hover power again (142.6 W for the same 1250 g).
7. **The figure numbers inside the images don't match the captions** (J). For example, the image titled "Fig. 3 — EKF…" is captioned Fig. 2, "Fig. 9 — Training" is captioned Fig. 5, and "Fig. 8 — Environmental" is captioned Fig. 4. This suggests the plots were made separately and renumbered. No plotting script for them is in the repo.
8. **Reference [11] differs between the papers.** It is "T. Sasaki, D. Fujiwara, M. Yoneda, IEEE Access 8, 101481–101496" in C and "Y. Yamazaki, C. Premachandra, C. J. Perera, IEEE Access 8, 101398–101405" in J, for the same title. Other references were also swapped (C [3] Zhao 2024 vs J [4] Wang 2019 for the same sentence; C "MAGNNET [8]" became J "DGN [7]"). The references should be checked one by one.
9. **The journal cites a source file in the paper:** "consistent with the noise model in `audio_module.py`" (§IV-B). That tells readers the audio is a noise model, which contradicts the Eq. 3/5 description of real GHDSS/MUSIC.
10. **C calls the system "fully implemented, production-grade"** (Contribution 1), and J repeats this. The Pixhawk path is a stub and the GNN never trained.
11. **The hardware claim can't be backed by the repo.** The project's environment has CPU-only torch, which contradicts "RTX 3080, GPU FP16" measurements. I can't see the machine, but nothing in the repo measured on a GPU.

---

## 5. What is genuinely consistent between paper and code

- 5-drone AirSim / LandscapeMountains setup, random victims, star-sweep patrol (the C Fig. 2 dashboard shows real runs).
- The linear battery model (C Eq. 3–4), plus the 20% / 40% delegation rule.
- The audio *model* constants: 4 mics, 10 cm, 16 kHz, 12 ± 1.5 dB GHDSS, SNR-scaled DoA noise, VAD thresholds. These match **J Eq. 4, 6, 7**, which describe them as a simulation.
- The pipeline order: audio lock → reroute 2 nearest → camera points at DoA → confirm at ≥ 0.85 → rescue package.
- GAT layer with 300 m edges (exists, but gets zero node features and isn't trained).
- Dashboard and mission log (C Fig. 2 is real).

---

## 6. Summary score

| Area | Conference | Journal |
|---|---|---|
| Simulation setup | mostly real | mostly real |
| Learned GNN-PPO navigation | not real | not real |
| Audio pipeline | formula, described as real DSP | formula, partly admitted |
| YOLO verification | not run | not run |
| Battery model | real (linear) | claimed Shepherd model doesn't exist |
| EKF, thermal, optical flow, deblur, comms model, datasets | — | none exist |
| **Every results table** | **no source** | **no source** |

This means the decision from the handoff (§10.2) is now concrete:
- **(a)** build the missing parts and re-run real experiments so the numbers come from code, or
- **(b)** rewrite the papers to describe what the code really does, with real (much lower) numbers, or
- **(c)** a mix: keep the honest simulation framework, report real measured results, and move unbuilt modules to "future work".

If either paper has been submitted, (b) or (c) needs to happen before anything else is published.

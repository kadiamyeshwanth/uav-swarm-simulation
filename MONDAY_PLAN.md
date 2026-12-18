# Monday plan (Sat 21 – Mon 23 Nov 2026)

`PROJECT_PLAN.md` estimates 9–11 weeks for WP-0..WP-8. This is the reduced scope that can be finished, with **real** (measured) results, by Monday. Long runs go overnight.

## Status at Saturday evening

- WP-0 ✅ (package layout, env bug fixes).
- WP-1 ~70%: UE 4.27.2 + AirSim 1.8.1 project builds; Mountain_01 flies with 5 drones; settings templates for 1/3/5/7/10 drones; env reads the drone list from settings. **In progress:** SwarmSAR_Mountain map (base PlayerStart + ~1,500 trees + ~350 rocks).

## Saturday night: finish WP-1 (minimum)

1. Finish SwarmSAR_Mountain, fly-test the spawn.
2. Victims: UE mannequin (from the engine's Third-Person template) in standing / lying poses; spawn at random ground positions each episode from Python; segmentation ID per victim.
3. Fog + time of day from Python (`simSetWeatherParameter`, `simSetTimeOfDay`).
4. Package `D:\SwarmSARBuild` (overnight if slow).

Dropped: Mixamo poses (mannequin only), dust.

## Sunday: perception + learning

| WP | Reduced scope | Dropped |
|---|---|---|
| WP-2 audio | Synthetic 4-mic signals (speech-like source + rotor harmonics), MUSIC DoA, energy VAD; DoA error vs SNR curve | GHDSS, real speech corpus |
| WP-3 vision | Pretrained YOLOv8n "person" detector on drone images; precision/recall vs segmentation ground truth; infrared blob detector | Fine-tuning, Wiener deblur, optical flow |
| WP-3 fusion | Bearing-intersection localiser from 2+ drones; localisation RMSE | Full EKF |
| WP-4 | Train MHA-/GNN-PPO in the headless FastEnv (overnight Sun→Mon, 3 seeds); linear energy model; Bernoulli packet loss | Shepherd LiPo model, Gilbert-Elliott channel |
| WP-5 | Baselines: random, lawnmower, greedy-nearest | Ablation grid (one ablation only: no-communication) |

## Monday: experiments + write-up

- WP-7: FastEnv, 3/5/10 drones × 4 methods × 30 episodes; 10 AirSim episodes with 5 drones for the trained policy and the lawnmower baseline. Mean ± 95% CI.
- `scripts/make_tables`, `scripts/make_figures` from raw logs.
- WP-8: README results section, reproduction steps, credits (Landscapes Pack CC-BY).

Dropped entirely: WP-6 PX4 SITL (backend interface stays, marked future work).

## Risks

- First-time mesh/texture builds in UE are slow (hours on first use). Mitigation: build overnight, reuse the derived-data cache.
- 10-drone AirSim frame rate on the RTX 3050: measured; if too low, 10-drone results come from FastEnv only (documented).
- Training may not beat lawnmower in two nights: report it honestly with learning curves.

# Disaster scenarios

SwarmSAR is evaluated in **clear**, **forest** and **night**, defined in [`scenarios.yaml`](scenarios.yaml). Each one changes what a sensor can do. Whether the results show *when* each sensor matters is an open question until the measurements below exist.

> **Smoke and fire: redefinition by contrast, pending one test** (owner's decision, 2026-11-22; replaces "dropped" in c1951b2). Fixed before measuring:
> - **Definition:** pine-to-sky contrast at 20 m relative to no fog = **0.136** (smoke) and **0.368** (fire). These are what a uniform 30 m / 60 m haze would give, but the claim is *contrast at 20 m* only, never a visibility in metres.
> - **Fog densities to test:** 0.218 (smoke) and 0.129 (fire), interpolated from existing 20 m data.
> - **Pass rule:** one fresh measurement, with another tree and another spot, within +-0.05 of the target. Each scenario passes or fails on its own.
> - **Stopping rule:** this is the seventh fog measure tried (six earlier ones failed, and an early "calibration" was wrong by more than 10x). If a scenario fails, it is reported as failed and dropped; no further metric or density is tried.
> - Until a scenario passes, it is not captured, fitted, evaluated or reported.

> **Not evidence:** every frame captured before the occlusion fix of 2026-11-22 (untagged trees and terrain did not hide victims in the segmentation and infrared images), and any thermal recall. The simulated thermal brightness is a function of the segmentation ID we assign to victims, so thermal detection is an *assumption*. The table below is design intent, not results.

| Scenario | Camera (RGB) | Thermal (IR) | Audio | What it tests |
|---|---|---|---|---|
| clear | good | good | quiet | baseline |
| forest | victims partly hidden by trees | partly hidden | wind in leaves | occlusion: audio has to guide the search |
| smoke (pending) | contrast 0.136 at 20 m | little affected | moderate noise | degraded vision |
| night | almost useless | unaffected | very quiet | darkness: thermal has to confirm |
| fire (pending) | contrast 0.368 at 20 m, flames | hot ground gives false alarms | very loud (70 dB) | every sensor stressed at once |

## Rules for every component

1. **`clear` must not change in FastEnv.** It reproduces the setup of the first training run (2026-11-21). (The Unreal map's lighting *did* change for every scenario, clear included, so Unreal images from before and after are not comparable.) Any code change must keep `scenario: clear` (and "no scenario given") bit-for-bit identical, so that run stays valid.
2. **One source of truth.** Every component reads its parameters from `scenarios.yaml`; no copies of the numbers in code.
3. **FastEnv sensor effects are measured, not invented.** FastEnv does not render images, so it needs a model of "probability the camera confirms a victim at distance *d*" per scenario. That model is **fitted to measurements in the Unreal build**: YOLO detections on frames captured in each scenario against segmentation ground truth, fitted by scene (frames of one scene are not independent), counting fully hidden victims as misses. Thermal curves are assumptions and must be labelled so. The fitted curves and the frames they came from are saved with the results. Until those measurements exist, FastEnv runs `clear` only.
4. **The truth is used only to generate the world.** Victim positions, occlusion and hot spots are used to *build* the scene or synthesise the sound. Detection, bearing and localisation use sensor data only.
5. **Everything is honest about being simulated.** Smoke is Unreal fog plus particle effects, fire is particle emitters, thermal is the AirSim infrared camera driven by segmentation IDs, and background noise is synthesised. The paper says so.

## Who builds what

| Part | Where | Done when |
|---|---|---|
| **Scene presets in Unreal:** trees over victims (forest), fog density from `visibility_m`, time of day, fire and smoke particle emitters, hot-spot meshes with a "hot" segmentation ID, victim poses | `unreal/scripts/`, `swarmsar/sim/scene.py` (`SceneController.apply_scenario(name, rng)`), packaged build | Each scenario loads in the packaged build. Screenshots of RGB, segmentation and IR for every scenario are saved in `unreal/screenshots/scenarios/`. |
| **Measurement capture:** fly over victims at set distances and altitudes in each scenario, save scene, segmentation and IR frames | `scripts/capture_scenario_frames.py` → `outputs/vision/scenarios/<name>/` | At least 200 frames per scenario, with ground truth |
| **Vision metrics per scenario:** YOLO and thermal precision/recall vs distance | `scripts/eval_vision.py` | A recall-vs-distance table per scenario and detector |
| **Audio background noise per scenario:** wind, foliage, distant fire, fire crackle at the given dB SPL | `swarmsar/perception/audio/signals.py` + `simulator.py` (`scenario=`) | DoA error and VAD precision/recall per scenario from `scripts/eval_audio.py` |
| **FastEnv scenarios:** camera/thermal confirmation probability curves fitted from the Unreal measurements; audio range from the audio evaluation; occlusion and hot-spot false alarms | `swarmsar/env/fast_env.py` (`scenario=`), `configs/eval_scenarios.yaml` | `clear` unchanged (test); per-scenario evaluation of all methods, 30 episodes each |

## Assets

- **Trees:** Open World Demo Collection (`Content/KiteDemo`), already in the project.
- **Fire and smoke particles:** Unreal Starter Content (`P_Fire`, `P_Smoke`), shipped with the engine as a feature pack.
- **Darkness:** the sun is rotated directly (`simSetTimeOfDay` has no effect in this map).
- **Smoke haze:** `simSetWeatherParameter` (Fog), with density mapped to `visibility_m` by a measured calibration curve.
- **Victims:** UE mannequins in standing and lying poses for now. Realistic humans and more poses (sitting, waving) need Mixamo, a separate later step that needs the owner's Adobe account.

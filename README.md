<div align="center">

# 🚁 SwarmSAR

### A swarm of drones for disaster search and rescue
**Audio-cued patrol · learned and scripted coordination · evaluated with controlled information flow**

![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![Unreal](https://img.shields.io/badge/Unreal_Engine-4.27-0E1128?logo=unrealengine&logoColor=white)
![AirSim](https://img.shields.io/badge/Microsoft-AirSim-0078D4)
![PyTorch](https://img.shields.io/badge/PPO-GNN_%7C_attention-EE4C2C?logo=pytorch&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest_%2B_ruff-2ea44f)
![Results](https://img.shields.io/badge/results-honest_%2F_negative_for_PPO-orange)

<img src="paper/figures/fig_unreal.jpg" width="49%" alt="Mountain valley in Unreal Engine"/> <img src="paper/figures/fig_dashboard.jpg" width="49%" alt="Mission control dashboard"/>

<sub>Left: the Unreal / AirSim mountain valley. Right: the mission-control dashboard (replay mode, labelled on screen).</sub>

</div>

---

## 💡 Why this project

After an earthquake or a flood, the first hours decide who is found alive. One drone covers little ground. A **swarm** can split the
area, hear a victim's call for help, send the nearest free drones, and confirm the find. SwarmSAR is a testbed for exactly this,
built so that every number can be traced to a logged run.

> **The honest headline.** With every drone acting only on messages it actually received, our two learned policies (PPO with a
> GNN or an attention encoder) are **slower than a well-tuned scripted lawnmower sweep**, and only 2 of 6 training runs learned in 1 M steps.
> We report this as it is. The value of the project is the fair, leak-controlled evaluation, not a win for the learner.

## 🧭 How a mission works

```mermaid
flowchart LR
    A[🛫 Patrol<br/>learned policy or scripted sweep] --> B[🔊 Hear a cue<br/>simulated voice: bearing + range]
    B --> C[📡 Call helpers<br/>up to 2 nearest free drones]
    C --> D[🎯 Close in<br/>on the estimated position]
    D --> E[✅ Confirm<br/>horizontal distance ≤ 10 m]
    E --> A
    S[(Scripted in the primary comparisons:<br/>help calls, collision recovery,<br/>battery hand-over)] -.-> C
```

## 🏗️ System architecture

```mermaid
flowchart TB
    subgraph FAST["⚡ FastEnv  (point-mass, fast)"]
      F1[Training: MAPPO-style PPO<br/>GNN or attention encoder]
      F2[Baselines: random · star sweep ·<br/>lawnmower · greedy]
      F3[Evaluation: paired Wilcoxon + Holm,<br/>fixed seed blocks]
    end
    subgraph UNREAL["🏔️ Unreal 4.27 + AirSim  (realistic demo)"]
      U1[5 drones, mannequin victims]
      U2[Scripted star-sweep patrol]
      U3[Day · Night · Fog visual modes]
    end
    subgraph UI["🖥️ Mission control (Python)"]
      D1[Live map, trends, event log]
      D2[Drone cameras, FastEnv live,<br/>Comparison, Final results]
    end
    FAST -- results tables and figures --> UI
    UNREAL -- telemetry --> UI
    FAST -. trained policies never run in Unreal yet .-> UNREAL
```

| Layer | What it is | Status |
|---|---|---|
| **FastEnv** | Point-mass simulator. All training and all method comparisons. | ✅ done |
| **Unreal + AirSim** | Realistic 3D mountain valley, 5 drones, mannequin victims, scripted patrol. | ✅ demo |
| **Dashboard** | Live map, camera tab, FastEnv live tab, honest final-results tab, Restart button. | ✅ demo |
| **Trained policy in Unreal** | PPO driving the AirSim drones. | ⏳ future work |
| **Camera detection (YOLO) in the loop** | Replace the 10 m distance rule. | ⏳ future work |

## 📊 What we measured

### Final test: drones act only on messages they received (seeds 11000–11029, evaluated once)

<div align="center">
<img src="results/received/learning_curves_all_runs.png" width="82%" alt="Learning curves of all six runs"/>

<sub>Rescue success during training, every run shown. GNN seed 2 and MHA seed 3 reach full rescue; the other four stay near 0.4 or rise slowly.</sub>
</div>

| Main setup, 5 drones | Mean time to all rescued | Unfinished episodes |
|---|---|---|
| **Tuned lawnmower (scripted)** | **28.4 s** | 0 % |
| GNN-PPO (mean of 3 runs) | 203 s | 26–67 % |
| MHA-PPO (mean of 3 runs) | 201 s | 26–67 % |

Both learned methods are significantly slower than the tuned lawnmower in all 18 tests (largest Holm-adjusted p ≈ 0.00016).
Full tables: [`results/received/`](results/received/). Protocol: [`configs/RETRAIN_PROTOCOL.md`](configs/RETRAIN_PROTOCOL.md).

### Earlier benchmark (information leaks present, seeds 9000–9029)

<div align="center">
<img src="results/figures/eval_fair_main.png" width="90%" alt="First benchmark, Main setup"/>
</div>

Lawnmower wins with 3 drones, no clear difference with 5, PPO wins with 10 (adjusted p = 0.012 / 0.008). We found the information
leaks ourselves, fixed them, and re-ran: the final claim is the table above, **not** this one.

## 🔬 What makes the evaluation fair

| Rule | How |
|---|---|
| No peeking | Tuning seeds 5000–5029. Final seeds 11000–11029, used once. |
| Fair baselines | Scripted baselines tuned on separate seeds, same speed, sensors and information limits. |
| Controlled information | `info_model: received`: a drone acts only on messages it actually received. |
| Honest statistics | Paired Wilcoxon signed-rank, Holm correction, training seeds averaged per run. |
| Negative results stay in | Failed runs are plotted and reported, not dropped. |

## 🎬 Run the live demo

Close heavy apps first (aim for 4 GB free RAM), then use three PowerShell windows.

```powershell
powershell -File scripts\launch_demo.ps1 -Drones 5 -SkyFix
```

```powershell
venv_fresh\Scripts\python.exe scripts\run_demo_mission.py --once --wait-enter --restart-button
```

```powershell
venv_fresh\Scripts\python.exe -m swarmsar.ui.demo_dashboard --live --confirm-radius 10
```

Check the dashboard shows 5 drones and 3 red victims, then press **Enter** in the mission window. Details: [`DEMO.md`](DEMO.md).
What to say and click for a presentation: [`PRESENTATION_GUIDE.md`](PRESENTATION_GUIDE.md).

## 🧪 Setup, tests and lint (Windows, Python 3.11)

```powershell
python -m venv venv_fresh
.\venv_fresh\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install --no-build-isolation --no-deps airsim==1.8.1
pip install --no-deps -e .
```

```powershell
python -m pytest -q
```

```powershell
python -m ruff check swarmsar scripts tests
```

AirSim settings: copy `unreal/settings/settings_5drones.json` to `%USERPROFILE%\Documents\AirSim\settings.json`.
Outputs go to `outputs/`, or to the folder in `SWARMSAR_OUTPUT_DIR`. Unreal setup: [`unreal/SETUP.md`](unreal/SETUP.md).

## 🗂️ Repository map

```
swarmsar/
  env/          FastEnv and DisasterEnv (mission logic, sensors, movement)
  sim/          AirSim connection and coordinate frames
  perception/   simulated audio and detector, YOLO wrapper (not wired in yet)
  agents/       GNN-PPO and MHA-PPO
  reporting/    rescue records, metrics logger
  ui/           mission-control dashboard
configs/        scenarios, evaluation and retraining protocols
scripts/        training, evaluation, tables, figures, demo launchers
results/        tables and figures (results/received = final test)
paper/          IEEE conference paper (LaTeX) and Overleaf zip
presentation/   slides and demo clips
tests/          pytest suite (fake AirSim client, no Unreal needed)
unreal/         AirSim settings and setup notes
```

## ⚠️ Limits (read before citing)

- The trained policies have **never run inside Unreal**. The Unreal demo uses the scripted star sweep.
- A victim counts as found by a **10 m distance rule with a simulated detector**, not by a camera model.
- Night and fog are **visual modes only**; no search results are claimed for them.
- Three training runs per encoder are too few to say how often a run learns.
- A demo mission can still miss a victim.

## 🔭 Future work

Longer training on a fresh pre-declared seed block · trained policy inside Unreal · YOLO camera detection in the live loop ·
night, fog and forest evaluation · real aerial datasets.

## 📄 Paper and credits

Paper: [`paper/main.tex`](paper/main.tex) (upload `paper/SwarmSAR_overleaf.zip` to Overleaf). The mountain terrain uses the
Landscapes Pack by DigitalTris Studio and the Open World Demo Collection, rendered with Unreal Engine (Epic Games) and AirSim.
Working notes: [`PROJECT_PLAN.md`](PROJECT_PLAN.md) · [`PAPER_VS_CODE.md`](PAPER_VS_CODE.md).

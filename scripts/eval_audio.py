"""
WP-2 audio evaluation: DoA error and VAD precision/recall vs SNR.

For each broadband SNR in -5..30 dB, ``--trials`` independent 1 s scenes are
synthesised (random source bearing, distance 5-50 m, rotor speed 75-115 rev/s,
random on/off speech segments, random mic position/gain errors). Each scene is
run through:

* GEVD-MUSIC with the energy+flatness VAD   (the pipeline used in the env)
* SEVD-MUSIC with the same VAD                (standard MUSIC, no whitening)
* GEVD-MUSIC with oracle VAD labels           (DoA upper bound; isolates VAD errors)

DoA error = absolute wrapped angle error vs the true bearing, over trials
where the VAD found >= 2 speech frames (detection rate reported separately).
VAD precision/recall are pooled over all 32 ms frames against the known
speech-present labels. Noise-only false-alarm rate and per-block runtime
(env block, 0.512 s, 5 drones) are also measured.

Outputs (default outputs/audio/):
  doa_trials.csv, doa_vs_snr.csv, vad_vs_snr.csv, summary.json, audio_eval.png

Usage:
  venv_fresh\\Scripts\\python.exe scripts/eval_audio.py [--trials 200] [--seed 0]
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from swarmsar.perception.audio.doa import MusicDoA, angle_error_deg          # noqa: E402
from swarmsar.perception.audio.pipeline import analyze                       # noqa: E402
from swarmsar.perception.audio.signals import (FS, Source, frame_labels,      # noqa: E402
                                               synthesize_scene)
from swarmsar.perception.audio.simulator import AudioSimulator               # noqa: E402
from swarmsar.perception.audio.vad import VoiceActivityDetector              # noqa: E402

SNRS = [-5, 0, 5, 10, 15, 20, 25, 30]
METHODS = [("gevd", "GEVD-MUSIC"), ("sevd", "SEVD-MUSIC"), ("oracle", "GEVD-MUSIC, oracle VAD")]


def run_trials(n_trials: int, seed: int, duration_s: float):
    rng = np.random.default_rng(seed)
    music = MusicDoA()
    n = int(duration_s * FS)
    rows, vad_rows = [], []
    for snr in SNRS:
        tp = fp = fn = tn = 0
        for t in range(n_trials):
            th = rng.uniform(-np.pi, np.pi)
            dist = rng.uniform(5.0, 50.0)
            rotor = rng.uniform(75.0, 115.0)
            sc = synthesize_scene(n, [Source(th, dist)], rng, rotor_hz=rotor, snr_db=float(snr))
            lab = frame_labels(sc.active)
            row = {"snr_db": snr, "trial": t, "true_bearing_deg": np.degrees(th),
                   "distance_m": dist, "rotor_hz": rotor, "speech_frames": int(lab.sum())}
            for key, _ in METHODS:
                res = analyze(sc.x, VoiceActivityDetector(), music,
                              method="gevd" if key == "oracle" else key,
                              oracle_vad=lab if key == "oracle" else None)
                row[f"{key}_detected"] = int(res.detected)
                row[f"{key}_err_deg"] = float(angle_error_deg(res.doa, th)) if res.detected else np.nan
                if key == "gevd":
                    act = res.vad[:len(lab)]
                    lb = lab[:len(act)]
                    tp += int((act & lb).sum()); fp += int((act & ~lb).sum())
                    fn += int((~act & lb).sum()); tn += int((~act & ~lb).sum())
                    row["vad_frames"] = int(act.sum())
            rows.append(row)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        vad_rows.append({"snr_db": snr, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                         "precision": prec, "recall": rec,
                         "f1": 2 * prec * rec / max(prec + rec, 1e-12)})
        print(f"SNR {snr:+3d} dB  VAD P={prec:.3f} R={rec:.3f}  " + "  ".join(
            f"{k}: med {np.nanmedian([r[f'{k}_err_deg'] for r in rows if r['snr_db'] == snr]):.2f} deg"
            for k, _ in METHODS), flush=True)
    return rows, vad_rows


def summarise(rows):
    out = []
    for snr in SNRS:
        sub = [r for r in rows if r["snr_db"] == snr]
        for key, label in METHODS:
            det = np.array([r[f"{key}_detected"] for r in sub], bool)
            e = np.array([r[f"{key}_err_deg"] for r in sub])[det]
            out.append({
                "snr_db": snr, "method": key, "label": label, "trials": len(sub),
                "detection_rate": det.mean(),
                "mean_err_deg": float(np.mean(e)) if e.size else np.nan,
                "median_err_deg": float(np.median(e)) if e.size else np.nan,
                "p90_err_deg": float(np.percentile(e, 90)) if e.size else np.nan,
                "rmse_deg": float(np.sqrt(np.mean(e ** 2))) if e.size else np.nan,
                "frac_le_5deg": float(np.mean(e <= 5)) if e.size else np.nan,
                "frac_le_10deg": float(np.mean(e <= 10)) if e.size else np.nan,
            })
    return out


def noise_only_false_alarms(blocks: int, seed: int):
    """Env wrapper with no survivors: fraction of 0.512 s steps reporting a detection."""
    a = AudioSimulator(acoustic_radius=60.0, seed=seed)
    a.set_survivor_positions([])
    return sum(a.detect_doa(0.0, 0.0)[0] for _ in range(blocks)) / blocks


def runtime_ms(steps: int, seed: int):
    a = AudioSimulator(acoustic_radius=60.0, seed=seed)
    a.set_survivor_positions([(10.0, 10.0), (-30.0, 20.0), (50.0, -40.0)])
    rng = np.random.default_rng(seed)
    a.detect_doa(0.0, 0.0)
    per_step = []
    for _ in range(steps):
        t0 = time.perf_counter()
        for _ in range(5):
            a.detect_doa(*rng.uniform(-60, 60, 2))
        per_step.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(per_step)), float(np.percentile(per_step, 95))


def write_csv(path: Path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot(summary, vad_rows, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401

    ink, muted, grid = "#1f1f1e", "#6b6a64", "#e4e3dd"
    colors = {"gevd": "#2a78d6", "sevd": "#eb6834", "oracle": "#1baf7a"}
    styles = {"gevd": ("o", "-"), "sevd": ("s", "-"), "oracle": ("^", "--")}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.6), constrained_layout=True)

    for key, label in METHODS:
        s = [r for r in summary if r["method"] == key]
        x = [r["snr_db"] for r in s]
        y = [r["mean_err_deg"] for r in s]
        m, ls = styles[key]
        ax1.plot(x, y, ls, marker=m, ms=5, lw=1.8, color=colors[key], label=label,
                 markeredgecolor="white", markeredgewidth=1.0)
    ax1.set_xlabel("Broadband SNR (dB)")
    ax1.set_ylabel("Mean absolute DoA error (deg)")
    ax1.set_title("DoA error vs SNR", color=ink, loc="left")
    ax1.set_yscale("log")
    ax1.set_yticks([0.5, 1, 2, 5, 10, 20])
    ax1.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.axhline(5.0, color=muted, lw=0.8, ls=":")
    ax1.text(SNRS[-1], 5.3, "5 deg", color=muted, ha="right", va="bottom", fontsize=8)
    ax1.legend(frameon=False, fontsize=8)

    x = [r["snr_db"] for r in vad_rows]
    ax2.plot(x, [r["precision"] for r in vad_rows], "-", marker="o", ms=5, lw=1.8,
             color=colors["gevd"], label="Precision", markeredgecolor="white")
    ax2.plot(x, [r["recall"] for r in vad_rows], "-", marker="s", ms=5, lw=1.8,
             color=colors["sevd"], label="Recall", markeredgecolor="white")
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("Broadband SNR (dB)")
    ax2.set_ylabel("Frame-level score (32 ms frames)")
    ax2.set_title("VAD precision / recall vs SNR", color=ink, loc="left")
    ax2.legend(frameon=False, fontsize=8, loc="lower right")

    for ax in (ax1, ax2):
        ax.grid(True, color=grid, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(SNRS)
    fig.savefig(path, dpi=200)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=1.0, help="seconds per trial")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "audio")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    rows, vad_rows = run_trials(args.trials, args.seed, args.duration)
    summary = summarise(rows)
    fa = noise_only_false_alarms(500, args.seed + 1)
    rt_mean, rt_p95 = runtime_ms(50, args.seed + 2)

    write_csv(args.out / "doa_trials.csv", rows)
    write_csv(args.out / "doa_vs_snr.csv", summary)
    write_csv(args.out / "vad_vs_snr.csv", vad_rows)
    plot(summary, vad_rows, args.out / "audio_eval.png")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True).stdout.strip()
    except Exception:
        commit = None
    meta = {
        "trials_per_snr": args.trials, "seed": args.seed, "trial_duration_s": args.duration,
        "snrs_db": SNRS, "git_commit": commit, "dirty_tree_possible": True,
        "env_noise_only_false_alarm_rate_per_step": fa,
        "env_runtime_ms_per_step_5_drones": {"mean": rt_mean, "p95": rt_p95},
        "wall_time_s": round(time.time() - t0, 1),
    }
    with open(args.out / "summary.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("\nDoA (mean / median abs error, deg; detection rate):")
    for r in summary:
        print(f"  {r['snr_db']:+3d} dB {r['method']:6s} mean {r['mean_err_deg']:6.2f}  "
              f"median {r['median_err_deg']:5.2f}  p90 {r['p90_err_deg']:6.2f}  det {r['detection_rate']:.2f}")
    print(f"Noise-only false alarms (env, per 0.512 s step): {fa:.4f}")
    print(f"Runtime, 5 drones per step: mean {rt_mean:.1f} ms, p95 {rt_p95:.1f} ms")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

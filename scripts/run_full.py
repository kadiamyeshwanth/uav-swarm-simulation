"""Unattended full training and one-time final evaluation (configs/RETRAIN_PROTOCOL.md). Resumable.

    python scripts/run_full.py      # log and done/failed line: outputs/train/full.log

Order: tune baselines for main/parity/area (received mode, seeds 5000-5029) -> MHA and GNN, training seeds
1-3, 1M steps each -> final evaluation once on 11000-11029 (main, parity, area) -> tables and pre-written tests.
Stops before the evaluation unless all six runs have a final checkpoint. One process at a time.
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_pilot as rp  # noqa: E402

from swarmsar import paths  # noqa: E402

rp.LOG = paths.output_dir("train") / "full.log"
TRAIN_SEEDS = (1, 2, 3)
SETUPS = ("main", "parity", "area")


def train(enc: str, seed: int) -> bool:
    run_dir = paths.output_dir("train", f"full_{enc}_s{seed}")
    if (run_dir / "final.pt").exists():
        return True
    cmd = ["scripts/train.py", "--config", f"configs/full_{enc}.yaml", "--seed", str(seed)]
    if (run_dir / "resume.pt").exists():
        cmd.append("--resume")
    code = rp.run(cmd, f"full_{enc}_s{seed}", fatal_code=2)
    if code == 2:
        rp.log(f"FAILED RUN {enc} seed {seed}: non-finite loss (reported, not replaced)")
    return (run_dir / "final.pt").exists()


def tuned_all() -> bool:
    import yaml

    if not rp.PARAMS.exists():
        return False
    return set(yaml.safe_load(rp.PARAMS.read_text(encoding="utf-8"))["setups"]) == set(SETUPS)


def main() -> None:
    rp.log("FULL START")
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    if not tuned_all():
        if rp.run(["scripts/tune_baselines.py", "--received"], "tune_all") != 0 or not tuned_all():
            raise RuntimeError("baseline tuning did not finish")
    ok = [train(enc, s) for s in TRAIN_SEEDS for enc in ("mha", "gnn")]
    if not all(ok):
        raise RuntimeError("not all six runs finished: the final evaluation is NOT run")
    for s in SETUPS:
        if rp.run(["scripts/evaluate.py", "--config", f"configs/eval_received_{s}.yaml", "--workers", "1"],
                  f"eval_{s}") != 0:
            raise RuntimeError(f"final evaluation of {s} failed")
    for s in SETUPS:
        rp.run(["scripts/make_tables.py", "--eval", f"outputs/eval/received_{s}", "--name", f"received_{s}",
                "--out", "results/received"], f"tables_{s}")
    if rp.run(["scripts/analyse_final.py"], "analyse") != 0:
        raise RuntimeError("analysis failed")
    rp.log("DONE")


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:      # noqa: BLE001 - the log must always end with DONE or FAILED
        rp.log(f"FAILED: {type(exc).__name__}: {exc}")
        raise

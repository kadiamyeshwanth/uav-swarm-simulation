"""scripts/analyse_final.py: 18 paired tests, training seeds averaged, Holm over all of them."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import analyse_final as af  # noqa: E402


def _frames(gap):
    rng = np.random.default_rng(1)
    out = {}
    for setup in af.SETUPS:
        rows = []
        for n in af.SIZES:
            for s in range(11000, 11030):
                base = rng.uniform(20, 60)
                rows.append((n, "lawnmower", float("nan"), "", s, base, 0))
                for m in af.PPO:
                    for ts in (1, 2, 3):
                        rows.append((n, m, ts, "x.pt", s, base + gap + (ts - 2), 0))
        out[setup] = pd.DataFrame(rows, columns=["n_drones", "method", "train_seed", "checkpoint", "seed", "horizon_time_s",
                                                 "all_rescued_censored"])
    return out


def test_eighteen_paired_tests_with_holm_over_all():
    t, per_seed = af.analyse(_frames(-5.0))
    assert len(t) == 18 and (t.n_pairs == 30).all()
    assert t["diff"].to_numpy() == pytest.approx(np.full(18, -5.0))
    assert (t.wilcoxon_p_holm18 >= t.wilcoxon_p).all() and (t.wilcoxon_p_holm18 < 0.05).all()
    assert (t.episodes_faster == 30).all()
    assert per_seed.shape == (6, 9)
    null, _ = af.analyse(_frames(0.0))
    assert (null.wilcoxon_p_holm18 == 1.0).all()


def test_configs_point_to_the_final_seeds_and_training_seeds():
    import yaml

    import run_full

    root = Path(__file__).resolve().parent.parent
    assert run_full.TRAIN_SEEDS == (1, 2, 3)
    for s in af.SETUPS:
        c = yaml.safe_load((root / "configs" / f"eval_received_{s}.yaml").read_text(encoding="utf-8"))
        assert c["seed_base"] == 11000 and c["episodes"] == 30 and c["n_drones"] == [3, 5, 10]
        assert c["env"]["info_model"] == "received" and c["baseline_setup"] == s
    for enc in ("mha", "gnn"):
        a = yaml.safe_load((root / "configs" / f"full_{enc}.yaml").read_text(encoding="utf-8"))
        b = yaml.safe_load((root / "configs" / f"pilot_{enc}_a.yaml").read_text(encoding="utf-8"))
        assert a == b and a["train"]["total_env_steps"] == 1_000_000

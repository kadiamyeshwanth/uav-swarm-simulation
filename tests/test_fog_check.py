import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "verify_fog_contrast", Path(__file__).resolve().parents[1] / "scripts" / "verify_fog_contrast.py")
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


def _rows(r_smoke, r_fire, sky=(200, 180, 190, 200), after=None):
    """Rows with clear contrast 0.5 and the requested contrast ratios."""
    c = [0.5, 0.5 * r_smoke, 0.5 * r_fire, 0.5 if after is None else after]
    labels = [("clear before", 0.0), ("smoke", 0.218), ("fire", 0.129), ("clear after", 0.0)]
    return [{"label": n, "density": d, "sky": s, "target": s * (1 - ci)} for (n, d), s, ci in zip(labels, sky, c, strict=False)]


def test_pass_and_fail_are_per_scenario():
    res, broken = v.judge(_rows(0.15, 0.50), [])
    assert broken == [] and res["smoke"]["pass"] is True and res["fire"]["pass"] is False


def test_broken_run_gives_no_verdict():
    for rows, pre in ((_rows(0.136, 0.368), ["mask"]), (_rows(0.136, 0.368, after=0.4), [])):
        res, broken = v.judge(rows, pre)
        assert broken and all(r["pass"] is None for r in res.values())


def test_stale_frame_is_broken():
    rows = _rows(0.136, 0.368)
    rows[2].update(sky=rows[1]["sky"], target=rows[1]["target"])   # fire shows the smoke frame
    res, broken = v.judge(rows, [])
    assert any("stale" in b for b in broken) and res["fire"]["pass"] is None


def test_sky_excludes_the_tree_and_strip_limit():
    gray = np.full((80, 100), 200.0)
    mask = np.zeros((80, 100), bool)
    mask[:60, 40:65] = True
    gray[mask] = 20.0
    assert v.levels(gray, mask) == (200.0, 20.0)
    assert v.mask_problems(mask) == []
    mask[:10, :] = True
    assert any("sky strip" in p for p in v.mask_problems(mask))

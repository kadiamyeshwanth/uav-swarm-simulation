"""`clear` (and no scenario) must stay bit-for-bit identical to the FastEnv of the first
training run (2026-11-21). Fingerprints in tests/data/fast_env_golden.json were written by
tests/golden_fast_env.py from the code *before* scenarios were added."""

import json
from pathlib import Path

import pytest

from tests.golden_fast_env import CASES, fingerprint

GOLDEN = json.loads((Path(__file__).parent / "data" / "fast_env_golden.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(CASES))
def test_default_env_unchanged(name):
    assert fingerprint(*CASES[name]) == GOLDEN[name]


@pytest.mark.parametrize("name", ["hard5_direct", "parity5_residual"])
def test_explicit_clear_unchanged(name):
    cfg, pol, seed = CASES[name]
    assert fingerprint({**cfg, "scenario": "clear"}, pol, seed) == GOLDEN[name]
    assert fingerprint({**cfg, "scenario": "clear", "sensor_model": "legacy"}, pol, seed) == GOLDEN[name]

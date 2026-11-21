"""
Scenario background noise for the 4-mic array (wind, foliage, fire).

Parameters come from ``configs/scenarios.yaml`` (``background_noise_type``,
``background_noise_db``); nothing is duplicated here.

Absolute level reference
------------------------
The speech model had no SPL scale, so one is fixed here:

* A shouting adult voice is taken as **88 dB SPL at 1 m** (``SHOUT_SPL_DB_1M``;
  shouting is typically 85-90 dB SPL at 1 m). The ``AudioSimulator`` source
  amplitude at 1 m (``amp_1m``) is defined to be this level.
* With the default calibration (``acoustic_radius`` 60 m, broadband SNR
  -3 dB at that radius) one model power unit is then 55.0 dB SPL, so the
  rotor ego-noise at the array (power 1.0) corresponds to ~55 dB SPL and the
  sensor noise (power 0.1) to ~45 dB SPL. That ego-noise figure is low for a
  real quadrotor (typically 70-85 dB SPL near the airframe); it is what the
  60 m design radius implies, and should be read as "ego-noise after passive
  isolation / mic placement". Stated as a limitation.

How the scenario level is applied
---------------------------------
The ``clear`` scenario (40 dB SPL, wind) is the baseline every earlier
result was produced with, and must stay bit-identical. Its ambient noise is
therefore taken to be already contained in the array's noise floor (sensor
noise alone is ~45 dB SPL equivalent). A scenario adds the **excess**
ambient power over clear: P_add = P(L_scenario) - P(L_clear), so its total
ambient equals its configured level. Scenarios at or below the clear level
(``night``, 35 dB) add nothing and behave exactly like ``clear`` for audio.

Noise field models (all multi-directional, none a single point source)
----------------------------------------------------------------------
* wind: diffuse field (24 plane waves, uniform azimuth, independent
  signals), low-frequency spectrum (corner 120 Hz, -12 dB/oct), slow gust
  amplitude modulation (0.2-2 Hz).
* foliage: diffuse rustle, band 0.8-6 kHz, fast bursty modulation (leaf flutter).
* fire roar: low-frequency (< ~250 Hz) noise from a few distinct directions.
* fire crackle: impulsive and broadband - Poisson clicks (log-normal
  amplitudes, 0.3-3 ms exponentially decaying noise bursts) from 8 directions
  spread over a ~120 deg fire front; low-passed and sparser when distant.

Mixtures (power fractions):
  wind               wind 1.0
  wind_foliage       wind 0.4, foliage 0.6
  wind_distant_fire  wind 0.5, roar 0.4 (2 directions), distant crackle 0.1
  fire_crackle       crackle 0.5, roar 0.35 (3 directions), wind 0.15
Each component is scaled to its share of the target power per block.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from scipy.signal import lfilter

from .signals import FS, MIC_POSITIONS, SOUND_SPEED

SHOUT_SPL_DB_1M = 88.0
SCENARIOS_YAML = Path(__file__).resolve().parents[3] / "configs" / "scenarios.yaml"
BASELINE_SCENARIO = "clear"
NOISE_TYPES = ("wind", "wind_foliage", "wind_distant_fire", "fire_crackle")
N_DIFFUSE_DIRS = 24


# ── scenario config ──────────────────────────────────────────────────────────

@lru_cache(maxsize=4)
def _load_yaml(path: str) -> Dict[str, dict]:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["scenarios"]


def load_scenario(name: str, path: Optional[Path] = None) -> dict:
    scen = _load_yaml(str(path or SCENARIOS_YAML))
    if name not in scen:
        raise KeyError(f"unknown scenario {name!r}; known: {sorted(scen)}")
    return dict(scen[name])


def spl_to_power(spl_db: float, amp_1m: float) -> float:
    """Model mean-square power of a sound at ``spl_db`` dB SPL, given that
    ``amp_1m`` (RMS amplitude) corresponds to SHOUT_SPL_DB_1M."""
    return amp_1m ** 2 * 10 ** ((spl_db - SHOUT_SPL_DB_1M) / 10.0)


def added_background_power(scenario: str, amp_1m: float, path: Optional[Path] = None) -> float:
    """Ambient power to add on top of the clear baseline (0 for clear and quieter)."""
    s = load_scenario(scenario, path)
    base = load_scenario(BASELINE_SCENARIO, path)
    return max(0.0, spl_to_power(s["background_noise_db"], amp_1m)
               - spl_to_power(base["background_noise_db"], amp_1m))


# ── field synthesis helpers ──────────────────────────────────────────────────

def _plane_wave_tf(n: int, fs: int, bearings: np.ndarray,
                   mic_pos: np.ndarray = MIC_POSITIONS) -> np.ndarray:
    """(D, M, F) transfer functions of far-field plane waves from ``bearings``."""
    w = 2j * np.pi * np.fft.rfftfreq(n, 1.0 / fs)
    u = np.stack([np.cos(bearings), np.sin(bearings)], axis=1)
    tau = -(u @ mic_pos.T) / SOUND_SPEED                         # (D, M)
    return np.exp(-w[None, None, :] * tau[:, :, None])


_DIFFUSE_CACHE: Dict[tuple, np.ndarray] = {}


def _diffuse_tf(n: int, fs: int) -> np.ndarray:
    key = (n, fs)
    if key not in _DIFFUSE_CACHE:
        b = np.linspace(-np.pi, np.pi, N_DIFFUSE_DIRS, endpoint=False)
        _DIFFUSE_CACHE[key] = _plane_wave_tf(n, fs, b)
    return _DIFFUSE_CACHE[key]


def _norm(x: np.ndarray, power: float) -> np.ndarray:
    p = float(np.mean(x ** 2))
    return x * math.sqrt(power / p) if p > 0 and power > 0 else np.zeros_like(x)


def _slow_envelope(n: int, fs: int, rng: np.random.Generator, f_c: float, depth: float) -> np.ndarray:
    """Positive random modulation envelope with bandwidth ~f_c Hz."""
    a = math.exp(-2 * math.pi * f_c / fs)
    e = lfilter([1 - a], [1, -a], lfilter([1 - a], [1, -a], rng.standard_normal(n)))
    e /= np.std(e) + 1e-12
    return np.maximum(1.0 + depth * e, 0.05)


def _diffuse_noise(n: int, fs: int, rng: np.random.Generator, shape: np.ndarray) -> np.ndarray:
    """(M, n) diffuse field: independent shaped noises from N_DIFFUSE_DIRS directions."""
    F = n // 2 + 1
    G = (rng.standard_normal((N_DIFFUSE_DIRS, F)) + 1j * rng.standard_normal((N_DIFFUSE_DIRS, F))) * shape
    X = (G[:, None, :] * _diffuse_tf(n, fs)).sum(axis=0)
    return np.fft.irfft(X, n=n, axis=1)


def _from_directions(sigs: np.ndarray, bearings: np.ndarray, fs: int) -> np.ndarray:
    """(K, n) source signals arriving from ``bearings`` -> (M, n) mic signals."""
    n = sigs.shape[1]
    X = (np.fft.rfft(sigs, axis=1)[:, None, :] * _plane_wave_tf(n, fs, bearings)).sum(axis=0)
    return np.fft.irfft(X, n=n, axis=1)


def wind(n, fs, rng):
    f = np.fft.rfftfreq(n, 1.0 / fs)
    shape = 1.0 / (1.0 + (f / 120.0) ** 2) * (f > 5)
    return _diffuse_noise(n, fs, rng, shape) * _slow_envelope(n, fs, rng, 1.0, 0.5)[None, :]


def foliage(n, fs, rng):
    f = np.fft.rfftfreq(n, 1.0 / fs)
    shape = 1.0 / np.sqrt((1 + (800.0 / np.maximum(f, 1.0)) ** 4) * (1 + (f / 6000.0) ** 4))
    env = _slow_envelope(n, fs, rng, 8.0, 1.0) ** 2              # bursty leaf flutter
    return _diffuse_noise(n, fs, rng, shape) * env[None, :]


def roar(n, fs, rng, n_dirs):
    f = np.fft.rfftfreq(n, 1.0 / fs)
    shape = 1.0 / np.sqrt(1.0 + (f / 250.0) ** 4) * (f > 20)
    K = n_dirs
    G = (rng.standard_normal((K, f.size)) + 1j * rng.standard_normal((K, f.size))) * shape
    sigs = np.fft.irfft(G, n=n, axis=1) * _slow_envelope(n, fs, rng, 0.5, 0.3)[None, :]
    return _from_directions(sigs, rng.uniform(-np.pi, np.pi, K), fs)


def crackle(n, fs, rng, rate_hz, distant, n_dirs=8, front_deg=120.0):
    """Impulsive broadband crackle from a fire front spread over ``front_deg``."""
    centre = rng.uniform(-np.pi, np.pi)
    bearings = centre + np.radians(front_deg) * (rng.random(n_dirs) - 0.5)
    sigs = np.zeros((n_dirs, n))
    n_ev = rng.poisson(rate_hz * n / fs)
    for _ in range(n_ev):
        k = rng.integers(n_dirs)
        t0 = rng.integers(n)
        tau = rng.uniform(0.3e-3, 3e-3) * fs
        L = min(int(6 * tau) + 1, n - t0)
        burst = rng.standard_normal(L) * np.exp(-np.arange(L) / tau)
        sigs[k, t0:t0 + L] += rng.lognormal(0.0, 1.0) * burst
    sigs = np.diff(sigs, axis=1, prepend=0.0)                      # emphasise highs: sharp clicks
    if distant:                                                    # air absorption + distance: low-pass
        a = math.exp(-2 * math.pi * 1500.0 / fs)
        sigs = lfilter([1 - a], [1, -a], sigs, axis=1)
    return _from_directions(sigs, bearings, fs)


def background_noise(n: int, noise_type: str, power: float, rng: np.random.Generator,
                     fs: int = FS) -> np.ndarray:
    """(M, n) background noise of ``noise_type`` with mean-square ``power`` at the mics."""
    if power <= 0:
        return np.zeros((len(MIC_POSITIONS), n))
    if noise_type == "wind":
        parts = [(wind(n, fs, rng), 1.0)]
    elif noise_type == "wind_foliage":
        parts = [(wind(n, fs, rng), 0.4), (foliage(n, fs, rng), 0.6)]
    elif noise_type == "wind_distant_fire":
        parts = [(wind(n, fs, rng), 0.5), (roar(n, fs, rng, 2), 0.4),
                 (crackle(n, fs, rng, rate_hz=15.0, distant=True), 0.1)]
    elif noise_type == "fire_crackle":
        parts = [(crackle(n, fs, rng, rate_hz=60.0, distant=False), 0.5),
                 (roar(n, fs, rng, 3), 0.35), (wind(n, fs, rng), 0.15)]
    else:
        raise ValueError(f"unknown background_noise_type {noise_type!r}; known: {NOISE_TYPES}")
    return sum(_norm(x, frac * power) for x, frac in parts)

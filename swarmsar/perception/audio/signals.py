"""
Multichannel signal synthesis for a UAV-mounted 4-microphone array.

Everything the downstream DSP sees is produced here as raw sampled waveforms:

* **Array**: 4 mics on a 10 cm square in the UAV body frame (x forward,
  y left, z up), sampled at 16 kHz.
* **Source**: a speech-like call for help. Voiced bursts are built from a
  glottal pulse train (f0 100-300 Hz with vibrato and declination), shaped by
  a glottal low-pass, lip radiation and three vowel formant resonators, plus
  formant-filtered aspiration noise. Bursts alternate with silences
  (on/off segments), which gives the frame-level ground truth for the VAD.
* **Propagation**: free field, spherical spreading (amplitude 1/r) and exact
  per-mic delays from the source position, applied as fractional delays in
  the frequency domain.
* **Ego-noise**: four rotors at the arm tips, each a blade-pass tone comb
  (BPF = blades x rotor speed, 50-250 Hz fundamental, harmonics up to 4 kHz)
  plus low-pass turbulence noise. Each rotor is a near-field point source, so
  the noise is spatially coherent and directional, as on a real airframe.
* **Sensor noise**: independent white noise per mic.

``synthesize_scene`` either uses physical levels (for the environment) or
rescales the noise to hit a requested broadband SNR (for evaluation).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import lfilter

FS = 16_000                     # Hz
SOUND_SPEED = 343.0             # m/s
N_MICS = 4
MIC_SIDE = 0.10                 # m, side of the square array
# Body frame (x forward, y left). Mic 0 front-left ... counter-clockwise.
MIC_POSITIONS = 0.5 * MIC_SIDE * np.array(
    [[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]], dtype=np.float64)

# Quad-X airframe: rotors at the arm tips, 6 cm above the array plane.
ROTOR_ARM = 0.17                # m from the centre along each axis
ROTOR_POSITIONS = np.array(
    [[ROTOR_ARM, ROTOR_ARM, 0.06], [-ROTOR_ARM, ROTOR_ARM, 0.06],
     [-ROTOR_ARM, -ROTOR_ARM, 0.06], [ROTOR_ARM, -ROTOR_ARM, 0.06]])
N_BLADES = 2
HOVER_ROTOR_HZ = 95.0           # rev/s at hover -> BPF 190 Hz

# Vowel formants F1-F3 (Hz), Peterson & Barney style averages.
VOWELS = np.array([
    [730, 1090, 2440],   # /a/
    [270, 2290, 3010],   # /i/
    [300, 870, 2240],    # /u/
    [530, 1840, 2480],   # /e/
    [570, 840, 2410],    # /o/
    [660, 1720, 2410],   # /ae/
], dtype=np.float64)
FORMANT_BW = np.array([90.0, 110.0, 170.0])


# ── Helpers ───────────────────────────────────────────────────────────────────

def _rfft_power(X: np.ndarray, n: int) -> np.ndarray:
    """Mean-square value of the real signal(s) whose rfft (last axis) is X."""
    p = np.abs(X) ** 2
    w = np.full(X.shape[-1], 2.0)
    w[0] = 1.0
    if n % 2 == 0:
        w[-1] = 1.0
    return (p * w).sum(axis=-1) / n ** 2


def _resonator(fc: float, bw: float, fs: int) -> Tuple[np.ndarray, np.ndarray]:
    r = math.exp(-math.pi * bw / fs)
    th = 2.0 * math.pi * fc / fs
    a = np.array([1.0, -2.0 * r * math.cos(th), r * r])
    b = np.array([a.sum()])          # unit gain at DC-ish; levels are renormalised anyway
    return b, a


def activity_segments(n: int, fs: int, rng: np.random.Generator,
                      on_s: Tuple[float, float] = (0.25, 0.9),
                      off_s: Tuple[float, float] = (0.15, 0.6),
                      p_start_on: float = 0.5) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Random alternating on/off segments. Returns (mask[n], [(start, end), ...] of on-segments)."""
    mask = np.zeros(n, dtype=bool)
    segs: List[Tuple[int, int]] = []
    t, on, first = 0, bool(rng.random() < p_start_on), True
    while t < n:
        L = int(rng.uniform(*(on_s if on else off_s)) * fs)
        if first:                      # start somewhere inside the first segment
            L = max(1, int(L * rng.random()))
            first = False
        e = min(n, t + L)
        if on and e - t > 0:
            mask[t:e] = True
            segs.append((t, e))
        t, on = e, not on
    return mask, segs


def speech_like(n: int, fs: int, rng: np.random.Generator,
                segments: Sequence[Tuple[int, int]]) -> np.ndarray:
    """Speech-like signal: voiced bursts in ``segments``, silence elsewhere.

    Normalised to unit RMS over the active samples.
    """
    x = np.zeros(n)
    ramp = int(0.02 * fs)
    for s, e in segments:
        L = e - s
        if L < 8:
            continue
        t = np.arange(L) / fs
        f0b = rng.uniform(100.0, 300.0)
        f0 = f0b * (1.0 + 0.05 * np.sin(2 * np.pi * rng.uniform(3, 6) * t + rng.uniform(0, 2 * np.pi))
                    - 0.12 * t / max(t[-1], 1e-3))
        phase = np.cumsum(f0 / fs) + rng.random()
        pulses = (np.diff(np.floor(phase), prepend=np.floor(phase[0])) > 0).astype(np.float64)
        g = lfilter([1.0], [1.0, -1.94, 0.9409], pulses)          # glottal low-pass (2 poles @ 0.97)
        g_rms = math.sqrt(np.mean(g ** 2)) + 1e-12
        exc = g + 0.15 * g_rms * rng.standard_normal(L)           # aspiration noise
        exc = lfilter([1.0, -0.97], [1.0], exc)                   # lip radiation (+6 dB/oct)
        formants = VOWELS[rng.integers(len(VOWELS))] * rng.uniform(0.9, 1.1)
        y = exc
        for fc, bw in zip(formants, FORMANT_BW, strict=True):
            b, a = _resonator(fc, bw, fs)
            y = lfilter(b, a, y)
        env = np.ones(L)
        if L > 2 * ramp:
            r = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, ramp))
            env[:ramp], env[-ramp:] = r, r[::-1]
        y = y * env
        y /= math.sqrt(np.mean(y ** 2)) + 1e-12
        x[s:e] = y * 10 ** (rng.normal(0.0, 1.5) / 20.0)          # per-burst loudness jitter
    active = np.zeros(n, dtype=bool)
    for s, e in segments:
        active[s:e] = True
    if active.any():
        x /= math.sqrt(np.mean(x[active] ** 2)) + 1e-12
    return x


def source_paths(bearing: float, distance: float,
                 mic_pos: np.ndarray = MIC_POSITIONS,
                 c: float = SOUND_SPEED) -> Tuple[np.ndarray, np.ndarray]:
    """Relative delays (s) and 1/r gains from a source at (bearing, distance) in the array plane."""
    src = distance * np.array([math.cos(bearing), math.sin(bearing)])
    d = np.linalg.norm(src[None, :] - mic_pos, axis=1)
    return (d - d.mean()) / c, 1.0 / np.maximum(d, 0.1)


def _rotor_paths(mic_pos: np.ndarray = MIC_POSITIONS, c: float = SOUND_SPEED):
    mic3 = np.hstack([mic_pos, np.zeros((len(mic_pos), 1))])
    d = np.linalg.norm(ROTOR_POSITIONS[:, None, :] - mic3[None, :, :], axis=2)   # (rotor, mic)
    return d / c, 1.0 / d


_ROTOR_TAU, _ROTOR_GAIN = _rotor_paths()
_ROTOR_TF_CACHE: dict = {}


def _rotor_transfer(n: int, fs: int) -> np.ndarray:
    """(rotor, mic, F) rotor-to-mic transfer functions (cached per block length)."""
    key = (n, fs)
    if key not in _ROTOR_TF_CACHE:
        w = 2j * np.pi * np.fft.rfftfreq(n, 1.0 / fs)
        _ROTOR_TF_CACHE[key] = _ROTOR_GAIN[:, :, None] * np.exp(-w[None, None, :] * _ROTOR_TAU[:, :, None])
    return _ROTOR_TF_CACHE[key]


def ego_noise_spectra(n: int, fs: int, rng: np.random.Generator,
                      rotor_hz: float = HOVER_ROTOR_HZ, n_harm: int = 20,
                      broadband_frac: float = 0.5) -> np.ndarray:
    """rfft spectra (rotor, F) of the four rotor source signals (before propagation).

    Tones are placed on exact FFT bins (resolution fs/n), i.e. stationary over
    the block; each rotor runs at a slightly different speed (1.5 % spread),
    as a flight controller trims them independently.
    """
    F = n // 2 + 1
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    R = np.zeros((4, F), dtype=np.complex128)
    revs = rotor_hz * (1.0 + 0.015 * rng.standard_normal(4))
    k = np.arange(1, n_harm + 1)
    for r in range(4):
        f = k * N_BLADES * revs[r]
        keep = f < 0.45 * fs
        bins = np.round(f[keep] * n / fs).astype(int)
        amp = k[keep] ** -0.7 * (n / 2.0)
        np.add.at(R[r], bins, amp * np.exp(2j * np.pi * rng.random(bins.size)))
    tonal_p = _rfft_power(R, n).mean()
    shape = 1.0 / np.sqrt(1.0 + (freqs / 1500.0) ** 2) * (freqs > 30.0)
    B = (rng.standard_normal((4, F)) + 1j * rng.standard_normal((4, F))) * shape
    B *= math.sqrt(broadband_frac / (1 - broadband_frac) * tonal_p / (_rfft_power(B, n).mean() + 1e-30))
    return R + B


@dataclass
class Source:
    bearing: float           # rad, in the array (body) frame
    distance: float          # m
    amp_1m: float = 1.0      # active-RMS amplitude at 1 m


@dataclass
class Scene:
    x: np.ndarray            # (M, n) microphone signals
    speech: np.ndarray       # (M, n) speech component only
    noise: np.ndarray        # (M, n) ego + sensor noise only
    active: np.ndarray       # (n,) True where any source is talking
    snr_db: float            # realised broadband SNR (speech over active samples / noise)
    fs: int = FS
    sources: List[Source] = field(default_factory=list)


def synthesize_scene(n: int, sources: Sequence[Source], rng: np.random.Generator,
                     rotor_hz: float = HOVER_ROTOR_HZ,
                     ego_power: float = 1.0, white_power: float = 0.1,
                     snr_db: Optional[float] = None, fs: int = FS,
                     mic_pos: np.ndarray = MIC_POSITIONS,
                     segments: Optional[Sequence[Sequence[Tuple[int, int]]]] = None,
                     mic_pos_std: float = 0.0015, mic_gain_db_std: float = 0.5,
                     components: bool = True) -> Scene:
    """Synthesise ``n`` samples of 4-channel array audio.

    Parameters
    ----------
    sources : list of Source (bearing in the body frame).
    ego_power : mean-square ego-noise at the mics at hover rotor speed; scales
        with (rotor_hz / hover)^4 (rotor noise grows steeply with tip speed).
    white_power : mean-square sensor noise per mic.
    snr_db : if given, the total noise is rescaled so that the broadband SNR
        (first source's speech power over its active samples, averaged over
        mics, divided by noise power) equals this value.
    segments : optional fixed on-segments per source (else random).
    mic_pos_std, mic_gain_db_std : array imperfection. The true mic positions
        are jittered (m, per axis) and each channel gets a random gain error
        (dB); the DoA estimator only knows the nominal geometry, as with a
        real, uncalibrated array.
    components : if False (physical levels only, ``snr_db`` must be None),
        skip building the separate speech/noise signals - faster; the
        returned ``speech``/``noise`` are then None and ``snr_db`` is NaN.
    """
    if not components and snr_db is not None:
        raise ValueError("snr_db scaling needs components=True")
    M = len(mic_pos)
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    w = 2j * np.pi * freqs

    true_pos = mic_pos + mic_pos_std * rng.standard_normal(mic_pos.shape)
    chan_gain = 10 ** (mic_gain_db_std * rng.standard_normal(M) / 20.0)

    S = np.zeros((M, freqs.size), dtype=np.complex128)
    active = np.zeros(n, dtype=bool)
    act0 = None
    for i, src in enumerate(sources):
        if segments is not None:
            segs = list(segments[i])
            mask = np.zeros(n, dtype=bool)
            for s, e in segs:
                mask[s:e] = True
        else:
            mask, segs = activity_segments(n, fs, rng)
        sig = speech_like(n, fs, rng, segs)
        tau, g = source_paths(src.bearing, src.distance, true_pos)
        S += np.fft.rfft(sig)[None, :] * (src.amp_1m * g)[:, None] * np.exp(-w[None, :] * tau[:, None])
        active |= mask
        if i == 0:
            act0 = mask

    # Ego-noise: rotors -> mics (near field)
    R = ego_noise_spectra(n, fs, rng, rotor_hz)
    E = (R[:, None, :] * _rotor_transfer(n, fs)).sum(axis=0)          # (M, F), nominal geometry
    E *= math.sqrt(ego_power * (rotor_hz / HOVER_ROTOR_HZ) ** 4 / (_rfft_power(E, n).mean() + 1e-30))
    Nf = E * chan_gain[:, None]
    white = math.sqrt(white_power) * rng.standard_normal((M, n))       # sensor noise

    if not components:
        x = np.fft.irfft((S + E) * chan_gain[:, None], n=n, axis=1) + white
        return Scene(x=x, speech=None, noise=None, active=active, snr_db=float("nan"),
                     fs=fs, sources=list(sources))

    speech = np.fft.irfft(S * chan_gain[:, None], n=n, axis=1)
    noise = np.fft.irfft(Nf, n=n, axis=1) + white
    p_n = float(np.mean(noise ** 2))
    if act0 is not None and act0.any():
        p_s = float(np.mean(speech[:, act0] ** 2))
    else:
        p_s = 0.0
    if snr_db is not None and p_s > 0:
        scale = math.sqrt(p_s / (10 ** (snr_db / 10.0)) / p_n)
        noise *= scale
        p_n *= scale ** 2
    real_snr = 10 * math.log10(p_s / p_n) if p_s > 0 else -np.inf
    return Scene(x=speech + noise, speech=speech, noise=noise, active=active,
                 snr_db=real_snr, fs=fs, sources=list(sources))


# ── Fast block rendering for the environment (pre-synthesised banks) ─────────

def speech_block(n: int, fs: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """One random speech block: (rfft spectrum (F,), active mask (n,))."""
    mask, segs = activity_segments(n, fs, rng)
    return np.fft.rfft(speech_like(n, fs, rng, segs)), mask


def ego_block(n: int, fs: int, rng: np.random.Generator, rotor_hz: float = HOVER_ROTOR_HZ,
              ego_power: float = 1.0) -> np.ndarray:
    """One random ego-noise block at the (nominal) mics: rfft spectra (M, F)."""
    R = ego_noise_spectra(n, fs, rng, rotor_hz)
    E = (R[:, None, :] * _rotor_transfer(n, fs)).sum(axis=0)
    return E * math.sqrt(ego_power * (rotor_hz / HOVER_ROTOR_HZ) ** 4 / (_rfft_power(E, n).mean() + 1e-30))


def render_block(n: int, sources: Sequence[Source], speech_specs: Sequence[np.ndarray],
                 ego_spec: np.ndarray, rng: np.random.Generator, white_power: float = 0.1,
                 fs: int = FS, mic_pos: np.ndarray = MIC_POSITIONS,
                 mic_pos_std: float = 0.0015, mic_gain_db_std: float = 0.5,
                 extra: Optional[np.ndarray] = None) -> np.ndarray:
    """Mix pre-synthesised speech/ego spectra into (M, n) mic signals.

    ``extra`` (M, n), e.g. scenario background noise, is added at the end
    (it draws nothing from ``rng``, so omitting it reproduces earlier output).

    Same physics as ``synthesize_scene`` (1/r spreading, exact per-mic
    delays, mic position/gain errors, white sensor noise), but the source
    waveforms come from a bank, so a block costs a few FFT-sized products.
    """
    M = len(mic_pos)
    w = 2j * np.pi * np.fft.rfftfreq(n, 1.0 / fs)
    true_pos = mic_pos + mic_pos_std * rng.standard_normal(mic_pos.shape)
    chan_gain = 10 ** (mic_gain_db_std * rng.standard_normal(M) / 20.0)
    X = ego_spec.copy()
    for src, spec in zip(sources, speech_specs, strict=True):
        tau, g = source_paths(src.bearing, src.distance, true_pos)
        X += spec[None, :] * (src.amp_1m * g)[:, None] * np.exp(-w[None, :] * tau[:, None])
    x = np.fft.irfft(X * chan_gain[:, None], n=n, axis=1) +         math.sqrt(white_power) * rng.standard_normal((M, n))
    return x if extra is None else x + extra


def frame_labels(active: np.ndarray, frame: int = 512) -> np.ndarray:
    """Ground-truth per-frame speech labels: frame is speech if >50 % of its samples are."""
    T = len(active) // frame
    return active[:T * frame].reshape(T, frame).mean(axis=1) > 0.5

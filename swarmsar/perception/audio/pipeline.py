"""
One-shot audio pipeline: STFT -> VAD -> (GEVD-)MUSIC over VAD-active frames.

No ground truth enters here; only the microphone signals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .doa import MusicDoA
from .vad import FRAME_LEN, VoiceActivityDetector, stft

HOP = FRAME_LEN // 2             # MUSIC snapshots: 50 % overlapping 32 ms frames
MIN_ACTIVE_FRAMES = 2            # need >= 2 VAD frames (64 ms) to report a DoA
MIN_NOISE_SNAPSHOTS = 8          # need >= 8 speech-absent snapshots for a noise covariance
QUIET_DB = 1.0                   # dB above the noise floor
NOISE_COV_TOL = 10 ** (2.0 / 10)  # reject a block noise covariance > 2 dB above the prior


def _power(K: np.ndarray) -> float:
    return float(np.real(np.trace(K, axis1=1, axis2=2)).sum())


@dataclass
class PipelineResult:
    vad: np.ndarray               # (T,) per-32 ms-frame decisions
    detected: bool
    doa: float = 0.0              # rad, array (body) frame; 0 if not detected
    peak_ratio: float = 0.0
    snr_band_db: float = -99.0    # estimated in-band SNR over active frames
    speech_band_power: float = 0.0
    noise_band_power: float = 0.0
    noise_cov: Optional[np.ndarray] = None   # (Fb, M, M) from speech-absent frames, if enough


def analyze(x: np.ndarray, vad: VoiceActivityDetector, music: MusicDoA,
            method: str = "gevd", noise_cov: Optional[np.ndarray] = None,
            oracle_vad: Optional[np.ndarray] = None,
            min_active: int = MIN_ACTIVE_FRAMES, noise_scale: float = 1.0) -> PipelineResult:
    """Run the pipeline on (M, n) mic signals.

    method : "gevd" (noise-whitened MUSIC) or "sevd" (standard MUSIC).
    noise_cov : prior noise covariance (used if this block has too few
        speech-absent snapshots of its own).
    oracle_vad : optional (T,) frame labels to use instead of the VAD output
        (evaluation only - separates VAD errors from DoA errors).
    """
    X = stft(x, FRAME_LEN, HOP)                      # (S, M, F) overlapping snapshots
    ratio = FRAME_LEN // HOP
    Xv = X[::ratio]                                  # non-overlapping 32 ms frames
    act, feats = vad.decide(vad.band_power(Xv), noise_scale)
    T = len(act)
    sel = act if oracle_vad is None else np.asarray(oracle_vad[:T], dtype=bool)

    # map each snapshot to the VAD frame containing its centre
    centre = (np.arange(len(X)) * HOP + FRAME_LEN // 2) // FRAME_LEN
    centre = np.minimum(centre, T - 1)
    snap_act = sel[centre]
    # speech-absent snapshots for the noise covariance: centre frame and both
    # neighbours inactive AND clearly noise-like (in-band energy within
    # QUIET_DB of the noise floor) - missed low-SNR speech frames would
    # otherwise leak into K and make GEVD cancel the source.
    busy = sel | (feats["energy_db"] > QUIET_DB)
    pad = np.concatenate([[False], busy, [False]])
    quiet_frame = ~(pad[:-2] | pad[1:-1] | pad[2:])
    snap_quiet = quiet_frame[centre]

    own_K = None
    if snap_quiet.sum() >= MIN_NOISE_SNAPSHOTS:
        own_K = music.covariance(X[snap_quiet])
        if noise_cov is not None and _power(own_K) > NOISE_COV_TOL * _power(noise_cov):
            own_K = None   # "quiet" frames louder than the known noise: speech leaked in

    res = PipelineResult(vad=act, detected=bool(sel.sum() >= min_active), noise_cov=own_K,
                         noise_band_power=feats["noise_band_power"])
    if sel.any():
        p_act = float(np.mean(feats["band_power"][sel]))
        res.speech_band_power = max(p_act - res.noise_band_power, 0.0)
        res.snr_band_db = float(10 * np.log10(res.speech_band_power / res.noise_band_power + 1e-12))
    if not res.detected:
        return res

    K = None
    if method == "gevd":
        K = own_K if own_K is not None else noise_cov
    res.doa, res.peak_ratio, _ = music.estimate(X[snap_act], K)
    return res

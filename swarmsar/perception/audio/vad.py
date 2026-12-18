"""
Voice activity detection: energy + spectral flatness, per 32 ms frame.

For each frame the mic-averaged power spectrum in the voice band
(300-3400 Hz) is divided by a noise PSD estimate, giving the a-posteriori
SNR per bin, gamma(f). Two features are computed:

* energy  = 10 log10(mean_f gamma)      -> speech raises in-band energy
* flatness = geomean_f gamma / mean_f gamma  -> voiced speech is harmonic and
  formant-shaped (peaky), while noise relative to its own PSD is flat

A frame is speech if energy > ``energy_db`` and flatness < ``flatness_max``.

The noise PSD is estimated blind (no ground truth): the mean spectrum of the
quietest ``quiet_pct`` % of frames of the block, optionally checked against a
running reference (see ``noise_psd``). Dividing by the noise PSD
also whitens the coloured rotor ego-noise, so its harmonic comb does not
look "peaky" to the flatness test.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from .signals import FS

FRAME_LEN = 512                  # 32 ms at 16 kHz
VAD_BAND = (300.0, 3400.0)


def stft(x: np.ndarray, nfft: int = FRAME_LEN, hop: int = FRAME_LEN // 4) -> np.ndarray:
    """Hann-windowed STFT of (M, n) signals -> (T, M, F) complex."""
    M, n = x.shape
    T = 1 + (n - nfft) // hop
    idx = np.arange(nfft)[None, :] + hop * np.arange(T)[:, None]        # (T, nfft)
    frames = x[:, idx] * np.hanning(nfft)[None, None, :]                # (M, T, nfft)
    return np.fft.rfft(frames, axis=-1).transpose(1, 0, 2)


class VoiceActivityDetector:
    def __init__(self, fs: int = FS, nfft: int = FRAME_LEN, band=VAD_BAND,
                 energy_db: float = 2.0, flatness_max: float = 0.75,
                 quiet_pct: float = 30.0, track: bool = False, ref_tol_db: float = 2.0):
        self.fs, self.nfft = fs, nfft
        freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
        self.bins = np.where((freqs >= band[0]) & (freqs <= band[1]))[0]
        self.energy_db = energy_db
        self.flatness_max = flatness_max
        self.quiet_pct = quiet_pct
        self.track = track
        self.ref_tol = 10 ** (ref_tol_db / 10.0)
        self._ref: Optional[np.ndarray] = None    # tracked noise PSD (nominal rotor scale)

    def band_power(self, X: np.ndarray) -> np.ndarray:
        """(T, M, F) STFT frames -> (T, Fb) mic-averaged in-band power."""
        return np.mean(np.abs(X[:, :, self.bins]) ** 2, axis=1)

    def noise_psd(self, P: np.ndarray) -> np.ndarray:
        """Mean spectrum of the quietest ``quiet_pct`` % of the frames.

        With ``track``, the block estimate is compared with a running
        reference: a block whose quiet frames are > ref_tol_db louder than
        the reference is speech-dominated (no real pause in it), so the
        reference is used instead; otherwise the reference is updated.
        """
        e = P.mean(axis=1)
        blk = P[e <= np.percentile(e, self.quiet_pct)].mean(axis=0) + 1e-20
        if not self.track:
            return blk
        if self._ref is not None and blk.sum() > self.ref_tol * self._ref.sum():
            return self._ref
        self._ref = blk if self._ref is None else 0.8 * self._ref + 0.2 * blk
        return blk

    def decide(self, P: np.ndarray, noise_scale: float = 1.0) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Classify (T, Fb) frame power spectra. Returns (active[T], features).

        noise_scale : expected ego-noise power relative to nominal for this
            block (from rotor-speed telemetry); the tracked reference is kept
            on the nominal scale, so a rotor speed change does not look like
            speech.
        """
        npsd = self.noise_psd(P / noise_scale) * noise_scale
        gamma = P / npsd[None, :]
        mean_g = gamma.mean(axis=1)
        energy = 10.0 * np.log10(mean_g + 1e-20)
        flat = np.exp(np.mean(np.log(gamma + 1e-20), axis=1)) / (mean_g + 1e-20)
        active = (energy > self.energy_db) & (flat < self.flatness_max)
        return active, {"energy_db": energy, "flatness": flat, "noise_psd": npsd,
                        "band_power": P.sum(axis=1), "noise_band_power": float(npsd.sum())}

    def __call__(self, x: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Run on (M, n) signals using non-overlapping 32 ms frames."""
        X = stft(x, self.nfft, self.nfft)
        return self.decide(self.band_power(X))

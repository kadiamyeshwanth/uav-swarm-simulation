"""
Broadband MUSIC direction-of-arrival estimation (azimuth, 1 deg grid).

Per frequency bin f in the analysis band:

1. Spatial covariance R(f) from STFT snapshots of the speech-active frames.
2. Optional noise whitening (GEVD-MUSIC, as used for drone audition in
   HARK): with a noise covariance K(f) = L L^H estimated from speech-absent
   frames, decompose W R W^H with W = L^-1. Directional rotor noise then
   becomes white and drops out of the signal subspace. Without K this is
   standard (SEVD) MUSIC.
3. Noise subspace U_n = eigenvectors of the M-1 smallest eigenvalues
   (one source assumed); pseudo-spectrum
       P_f(theta) = |W a|^2 / sum_i |u_i^H W a(theta)|^2
   with far-field steering a_m(theta) = exp(+j 2 pi f p_m.u(theta) / c).
4. Broadband combination: each P_f normalised to peak 1, averaged with
   weight = narrowband SNR estimate (lambda_max / mean(lambda_noise) - 1), so
   bins carrying speech harmonics dominate and alias peaks average out.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .signals import FS, MIC_POSITIONS, SOUND_SPEED
from .vad import FRAME_LEN

DOA_BAND = (300.0, 3000.0)


class MusicDoA:
    def __init__(self, mic_pos: np.ndarray = MIC_POSITIONS, fs: int = FS,
                 nfft: int = FRAME_LEN, band=DOA_BAND, grid_deg: float = 1.0,
                 c: float = SOUND_SPEED, n_sources: int = 1, bin_step: int = 2):
        self.M = len(mic_pos)
        self.n_sources = n_sources
        freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
        # every ``bin_step``-th bin (62.5 Hz spacing by default): halves the cost,
        # adjacent 31.25 Hz bins of a Hann-windowed frame are strongly correlated anyway
        self.bins = np.where((freqs >= band[0]) & (freqs <= band[1]))[0][::bin_step]
        self.freqs = freqs[self.bins]
        self.grid = np.deg2rad(np.arange(-180.0, 180.0, grid_deg))
        u = np.stack([np.cos(self.grid), np.sin(self.grid)], axis=1)          # (D, 2)
        proj = u @ mic_pos.T                                                  # (D, M)
        # (Fb, D, M) steering vectors
        self.A = np.exp(2j * np.pi * self.freqs[:, None, None] * proj[None, :, :] / c)

    def covariance(self, X: np.ndarray) -> np.ndarray:
        """(T, M, F) full STFT snapshots -> (Fb, M, M) band covariance."""
        Xb = X[:, :, self.bins].transpose(2, 1, 0)                            # (Fb, M, T)
        return (Xb @ Xb.conj().transpose(0, 2, 1)) / max(len(X), 1)

    def spectrum(self, R: np.ndarray, K: Optional[np.ndarray] = None
                 ) -> Tuple[np.ndarray, np.ndarray]:
        """Broadband pseudo-spectrum over the grid and per-bin weights."""
        M, ns = self.M, self.n_sources
        if K is not None:
            reg = 1e-6 * np.real(np.trace(K, axis1=1, axis2=2))[:, None, None] / M
            L = np.linalg.cholesky(K + reg * np.eye(M)[None])
            Wm = np.linalg.inv(L)                                             # (Fb, M, M)
            Rw = Wm @ R @ Wm.conj().transpose(0, 2, 1)
            Aw = self.A @ Wm.transpose(0, 2, 1)                               # (Fb, D, M)
        else:
            Rw, Aw = R, self.A
        lam, U = np.linalg.eigh(Rw)                                           # ascending
        Un = U[:, :, :M - ns]                                                 # (Fb, M, M-ns)
        proj = Aw @ Un.conj()                                                 # (Fb, D, M-ns)
        den = np.sum(proj.real ** 2 + proj.imag ** 2, axis=2)
        num = np.sum(Aw.real ** 2 + Aw.imag ** 2, axis=2)
        P = num / np.maximum(den, 1e-12)                                      # (Fb, D)
        P /= P.max(axis=1, keepdims=True)
        lam_n = np.maximum(lam[:, :M - ns].mean(axis=1), 1e-20)
        wgt = np.maximum(lam[:, -1] / lam_n - 1.0, 0.0)
        if wgt.sum() <= 0:
            wgt = np.ones_like(wgt)
        return (wgt[:, None] * P).sum(axis=0) / wgt.sum(), wgt

    def estimate(self, X: np.ndarray, K: Optional[np.ndarray] = None
                 ) -> Tuple[float, float, np.ndarray]:
        """DoA from (T, M, F) snapshots. Returns (theta_rad, peak_ratio, spectrum).

        peak_ratio = spectrum peak / spectrum mean (>= 1, higher = sharper).
        """
        P, _ = self.spectrum(self.covariance(X), K)
        i = int(np.argmax(P))
        return float(self.grid[i]), float(P[i] / (P.mean() + 1e-12)), P


def angle_error_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Absolute wrapped angle difference in degrees (inputs in radians)."""
    d = (np.asarray(a) - np.asarray(b) + np.pi) % (2 * np.pi) - np.pi
    return np.abs(np.degrees(d))

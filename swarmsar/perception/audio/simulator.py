"""
AudioSimulator: per-drone acoustic perception for the SAR environment.

Each ``detect_doa`` call simulates one 0.512 s block of 4-channel audio at
the drone's position and runs the real DSP chain on it:

    synthesis (signals.py)  ->  VAD (vad.py)  ->  GEVD-MUSIC DoA (doa.py)

The true survivor positions are used **only** to synthesise the waveforms
(the physics). VAD decisions, the DoA bearing and the range estimate are
computed from the microphone signals alone.

Calibration: the source level is set so that the broadband SNR (speech over
ego + sensor noise, at hover) equals ``snr_at_radius_db`` at
``acoustic_radius`` metres, with 1/r spreading. Each call adds a +-2 dB
(1 sigma) loudness variation of the caller. Sources beyond 1.5x the radius
(SNR < snr_at_radius_db - 3.5 dB, where detection becomes rare) are
skipped to save time; noise-only blocks are still processed, so false
alarms are real.

For speed, the source and ego-noise waveforms are drawn from banks
synthesised once at construction (64 speech blocks, 16 ego-noise blocks);
the geometry (delays, spreading, mic errors), caller loudness and sensor
noise are drawn fresh for every block. ``scripts/eval_audio.py`` uses fully
fresh synthesis per trial.

Scenarios (``scenario=``, see ``configs/scenarios.yaml`` and
``background.py``): diffuse / multi-directional background noise (wind,
foliage, distant fire, fire crackle) is added at the scenario's dB SPL. The
SPL reference is a shout of 88 dB SPL at 1 m (= ``amp_1m``). ``None``,
``"clear"`` and scenarios no louder than clear (``"night"``) add nothing and
reproduce the baseline output bit for bit for the same seed.

Previous versions returned ``truth + Gaussian noise``; ``noise_std_deg`` is
kept in the signature for compatibility but no longer used: the DoA error
now emerges from the signal processing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .doa import MusicDoA
from .background import added_background_power, background_noise, load_scenario
from .pipeline import analyze
from .signals import (FS, HOVER_ROTOR_HZ, MIC_SIDE, N_MICS, Source, ego_block,
                      render_block, speech_block, synthesize_scene)
from .vad import FRAME_LEN, VoiceActivityDetector, stft

BLOCK_SAMPLES = 8192             # 0.512 s per env step = 16 VAD frames
EGO_POWER = 1.0
WHITE_POWER = 0.1
SPEECH_BANK = 64                 # pre-synthesised 0.512 s speech blocks
EGO_BANK = 16                    # pre-synthesised ego-noise blocks (hover +- 5 % rotor speed)
BACKGROUND_BANK = 16             # pre-synthesised background blocks (scenarios louder than clear)
SOURCE_CUTOFF = 1.5              # x acoustic_radius; beyond, SNR < radius SNR - 3.5 dB: skipped for speed


@dataclass
class AudioFrame:
    """Result of one ``detect_doa`` call."""
    snr_db: float = -99.0          # estimated in-band (300-3400 Hz) SNR over speech frames
    doa_angle_rad: float = 0.0     # estimated bearing, world frame, [-pi, pi)
    vad_active: bool = False       # enough speech frames to report a DoA
    vad_frames: int = 0            # speech frames out of the block's 16
    energy_voice: float = 0.0      # estimated in-band speech power
    energy_noise: float = 0.0      # estimated in-band noise power
    distance_est: float = float("inf")   # range from received level (m); NOT ground truth
    confidence: float = 0.0        # [0, 1]
    peak_ratio: float = 0.0        # MUSIC spectrum peak / mean
    rotor_hz: float = HOVER_ROTOR_HZ


class AudioSimulator:
    """
    Usage
    -----
    audio = AudioSimulator(acoustic_radius=60.0)
    audio.set_survivor_positions([(sx, sy), ...])
    detected, doa = audio.detect_doa(uav_x, uav_y)       # doa in the world frame
    if detected:
        r = audio.get_range_estimate()
    """

    def __init__(self, acoustic_radius: float = 60.0, noise_std_deg: float = 5.0,
                 snr_at_radius_db: float = -3.0, method: str = "gevd",
                 seed: Optional[int] = None, block_samples: int = BLOCK_SAMPLES,
                 scenario: Optional[str] = None, fresh_synthesis: bool = False):
        """
        scenario : name in configs/scenarios.yaml; None == "clear" (baseline).
        fresh_synthesis : synthesise every block from scratch instead of
            drawing waveforms from the banks (slower; used by the evaluation).
        """
        self.acoustic_radius = float(acoustic_radius)
        self.noise_std_deg = noise_std_deg            # unused, kept for API compatibility
        self.snr_at_radius_db = snr_at_radius_db
        self.method = method
        self.block_samples = block_samples
        self.rng = np.random.default_rng(seed)
        noise_p = EGO_POWER + WHITE_POWER
        self.amp_1m = math.sqrt(noise_p * 10 ** (snr_at_radius_db / 10.0)) * self.acoustic_radius

        self.music = MusicDoA()
        # noise reference shared by all drones (same airframe, same ego-noise)
        self.vad = VoiceActivityDetector(track=True)
        self._noise_cov: Optional[np.ndarray] = None
        self._p1_band = self._calibrate_band_power()
        # Waveform banks: synthesising every block from scratch costs ~1-2 ms
        # per source; drawing from banks keeps 5 drones inside the step budget.
        n = self.block_samples
        self._speech_bank = [speech_block(n, FS, self.rng) for _ in range(SPEECH_BANK)]
        self._ego_rotor = HOVER_ROTOR_HZ * (1 + 0.05 * self.rng.standard_normal(EGO_BANK))
        self._ego_bank = [ego_block(n, FS, self.rng, r, EGO_POWER) for r in self._ego_rotor]

        # Scenario background. Drawn after the baseline banks and only when the
        # scenario is louder than clear, so the baseline RNG stream is untouched.
        self.scenario = scenario or "clear"
        self.fresh_synthesis = fresh_synthesis
        self.background_type: Optional[str] = None
        self.background_power = 0.0
        if scenario is not None:
            cfg = load_scenario(scenario)
            self.background_type = cfg["background_noise_type"]
            self.background_power = added_background_power(scenario, self.amp_1m)
        self._bg_bank: List[np.ndarray] = []
        if self.background_power > 0 and not fresh_synthesis:
            self._bg_bank = [background_noise(n, self.background_type, self.background_power, self.rng)
                             for _ in range(BACKGROUND_BANK)]
        # Evaluation only (never read by the pipeline): speech-present mask of
        # the nearest source in the last block, for VAD precision/recall.
        self.last_truth_active: Optional[np.ndarray] = None
        self.last_vad: Optional[np.ndarray] = None   # per-frame VAD decisions of the last block

        self.survivor_positions: List[Tuple[float, float]] = []
        self._last_frame: Optional[AudioFrame] = None
        self._frame_history: List[AudioFrame] = []

    # ── calibration (speech only, known level; done once) ───────────────────
    def _calibrate_band_power(self) -> float:
        """Mean in-band power per speech frame of a unit-level source at 1 m."""
        rng = np.random.default_rng(12345)
        n = 16 * FS
        segs = [(s, min(s + int(0.6 * FS), n)) for s in range(0, n, int(0.8 * FS))]
        sc = synthesize_scene(n, [Source(0.0, 1.0, 1.0)], rng, ego_power=0.0, white_power=1e-12,
                              segments=[segs], mic_pos_std=0.0, mic_gain_db_std=0.0)
        X = stft(sc.speech, FRAME_LEN, FRAME_LEN)
        tmp = VoiceActivityDetector()
        P = tmp.band_power(X).sum(axis=1)
        lab = sc.active[:len(P) * FRAME_LEN].reshape(len(P), FRAME_LEN).mean(1) > 0.5
        return float(P[lab].mean())

    # ── public API (used by DisasterEnv, rescue package, UI) ────────────────
    def set_survivor_positions(self, positions: List[Tuple[float, float]]) -> None:
        self.survivor_positions = [(float(x), float(y)) for x, y in positions]

    def add_survivor_position(self, x: float, y: float) -> None:
        self.survivor_positions.append((float(x), float(y)))

    def detect_doa(self, uav_x: float, uav_y: float, yaw: float = 0.0,
                   rotor_hz: Optional[float] = None) -> Tuple[bool, float]:
        """Simulate one audio block at the UAV and run VAD + MUSIC.

        yaw : UAV heading (rad). The array is body-fixed; the estimate is
            rotated back to the world frame. With the default 0 the body and
            world frames coincide.
        rotor_hz : rotor speed (rev/s); default hover with 5 % variation.
        Returns (detected, doa_world_rad); doa is 0.0 when not detected.
        """
        frame = self._run(uav_x, uav_y, yaw, rotor_hz)
        self._last_frame = frame
        self._frame_history.append(frame)
        if len(self._frame_history) > 10:
            self._frame_history.pop(0)
        return (True, frame.doa_angle_rad) if frame.vad_active else (False, 0.0)

    def get_range_estimate(self) -> float:
        """Range (m) from the received speech level of the last block, inf if nothing heard."""
        if self._last_frame is None or not self._last_frame.vad_active:
            return float("inf")
        return self._last_frame.distance_est

    def get_snr_db(self) -> float:
        return self._last_frame.snr_db if self._last_frame else -99.0

    def vad_check(self) -> bool:
        return bool(self._last_frame.vad_active) if self._last_frame else False

    def get_audio_snippet(self) -> dict:
        """Serialisable evidence for the rescue package."""
        if self._last_frame is None:
            return {}
        f = self._last_frame
        return {
            "algorithm": f"energy+flatness VAD, broadband {self.method.upper()}-MUSIC",
            "mic_array": f"{N_MICS}-channel square, {MIC_SIDE:.2f} m side",
            "sample_rate_hz": FS,
            "block_s": round(self.block_samples / FS, 3),
            "snr_db": round(f.snr_db, 2),
            "doa_angle_deg": round(math.degrees(f.doa_angle_rad), 1),
            "vad_active": f.vad_active,
            "vad_frames": f.vad_frames,
            "voice_band_energy": round(f.energy_voice, 6),
            "noise_residual": round(f.energy_noise, 6),
            "distance_est_m": round(f.distance_est, 1) if math.isfinite(f.distance_est) else None,
            "music_peak_ratio": round(f.peak_ratio, 3),
            "pipeline_confidence": round(f.confidence, 3),
        }

    def get_telemetry(self) -> dict:
        if self._last_frame is None:
            return {"snr_db": -99, "doa_deg": 0, "vad": False, "confidence": 0}
        f = self._last_frame
        recent = [fr.snr_db for fr in self._frame_history if fr.vad_active]
        return {
            "snr_db": round(f.snr_db, 1),
            "doa_deg": round(math.degrees(f.doa_angle_rad), 1),
            "vad": f.vad_active,
            "vad_frames": f.vad_frames,
            "confidence": round(f.confidence, 3),
            "voice_energy": round(f.energy_voice, 6),
            "peak_snr_db": round(max(recent, default=-99), 1),
        }

    # ── internals ───────────────────────────────────────────────────────────
    def _run(self, ux: float, uy: float, yaw: float, rotor_hz: Optional[float]) -> AudioFrame:
        n = self.block_samples
        if rotor_hz is None and self.fresh_synthesis:
            rhz = float(HOVER_ROTOR_HZ * (1 + 0.05 * self.rng.standard_normal()))
            ego = ego_block(n, FS, self.rng, rhz, EGO_POWER)
        elif rotor_hz is None:
            k = int(self.rng.integers(EGO_BANK))
            rhz, ego = float(self._ego_rotor[k]), self._ego_bank[k]
        else:
            rhz, ego = float(rotor_hz), ego_block(self.block_samples, FS, self.rng, rotor_hz, EGO_POWER)
        sources, specs, masks = [], [], []
        for sx, sy in self.survivor_positions:
            d = math.hypot(sx - ux, sy - uy)
            if d > SOURCE_CUTOFF * self.acoustic_radius:
                continue
            body_bearing = math.atan2(sy - uy, sx - ux) - yaw
            amp = self.amp_1m * 10 ** (2.0 * self.rng.standard_normal() / 20.0)
            sources.append(Source(body_bearing, max(d, 1.0), amp))
            if self.fresh_synthesis:
                spec, mask = speech_block(n, FS, self.rng)
            else:
                spec, mask = self._speech_bank[int(self.rng.integers(SPEECH_BANK))]
            specs.append(spec)
            masks.append((d, mask))
        self.last_truth_active = min(masks, key=lambda t: t[0])[1] if masks else np.zeros(n, bool)

        bg = None
        if self.background_power > 0:
            bg = background_noise(n, self.background_type, self.background_power, self.rng)                 if self.fresh_synthesis else self._bg_bank[int(self.rng.integers(BACKGROUND_BANK))]
        x = render_block(n, sources, specs, ego, self.rng, white_power=WHITE_POWER, extra=bg)
        # ego-noise power grows ~ rotor_speed^4; normalise the VAD noise reference by it
        # and keep the noise covariance on the same nominal scale.
        scale = (rhz / HOVER_ROTOR_HZ) ** 4
        res = analyze(x, self.vad, self.music, method=self.method,
                      noise_cov=None if self._noise_cov is None else self._noise_cov * scale,
                      noise_scale=scale)
        if res.noise_cov is not None:
            res.noise_cov = res.noise_cov / scale
        if res.noise_cov is not None:
            self._noise_cov = res.noise_cov if self._noise_cov is None else \
                0.7 * self._noise_cov + 0.3 * res.noise_cov

        self.last_vad = res.vad
        f = AudioFrame(rotor_hz=rhz, vad_frames=int(res.vad.sum()),
                       energy_noise=res.noise_band_power)
        if res.vad.any():
            f.snr_db = res.snr_band_db
            f.energy_voice = res.speech_band_power
        if res.detected:
            f.vad_active = True
            f.doa_angle_rad = float((res.doa + yaw + math.pi) % (2 * math.pi) - math.pi)
            f.peak_ratio = res.peak_ratio
            if res.speech_band_power > 0:
                f.distance_est = float(self.amp_1m * math.sqrt(self._p1_band / res.speech_band_power))
            f.confidence = float(min(1.0, f.vad_frames / 8.0) * min(1.0, max(f.snr_db, 0.0) / 15.0))
        return f

"""
audio_module.py  —  UAV Swarm Acoustic Perception Pipeline
============================================================
Implements a full software simulation of the HARK-style acoustic chain:

  Stage 1 — GHDSS  (Geometric High-order Decorrelation-based Source Separation)
             Removes directional propeller ego-noise using beamforming geometry.
             Returns residual noise power and estimated SNR improvement (dB).

  Stage 2 — MUSIC  (Multiple Signal Classification)
             Computes Direction-of-Arrival (DoA) from inter-microphone
             time-delay-of-arrival (TDOA), degraded by realistic array noise
             that scales with 1/SNR.

  Stage 3 — VAD    (Voice Activity Detection)
             Checks whether the isolated signal's energy profile matches
             the human voice frequency band (300–3400 Hz) vs. residual
             propeller harmonics (50–250 Hz).
             Based on ETSI EN 301 178 energy-band thresholding.

Reference: Nakadai et al., "HARK: Open-source Robot Audition Software",
           2010 International Conference on Intelligent Robots and Systems.
"""

import math
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, List

# ── 4-Channel Array Geometry (PlayStation Eye / HARK standard layout) ─────────
# Square array, 10 cm baseline, in UAV body frame [x, y] (metres)
MIC_POSITIONS = np.array([
    [ 0.05,  0.05],   # Mic 0: Front-Right
    [-0.05,  0.05],   # Mic 1: Front-Left
    [-0.05, -0.05],   # Mic 2: Rear-Left
    [ 0.05, -0.05],   # Mic 3: Rear-Right
], dtype=np.float64)

SOUND_SPEED       = 343.0    # m/s at 20 °C sea level
SAMPLE_RATE       = 16_000   # Hz — HARK standard
N_MICS            = 4

# Human voice frequency band (IEC 60268-16)
VOICE_FREQ_LOW    = 300      # Hz
VOICE_FREQ_HIGH   = 3_400    # Hz

# Quadrotor propeller fundamental + blade-pass harmonics
PROP_FREQ_LOW     = 50       # Hz
PROP_FREQ_HIGH    = 250      # Hz

# GHDSS typical attenuation for quadrotor ego-noise
GHDSS_SUPPRESSION_DB_MEAN = 12.0   # dB — from Nakadai 2010 bench tests
GHDSS_SUPPRESSION_DB_STD  =  1.5   # dB — inter-trial variability

# VAD decision thresholds (ETSI EN 301 178 profile)
VAD_SNR_THRESHOLD_DB      =  3.0   # Minimum post-GHDSS SNR to trigger VAD
VAD_ENERGY_THRESHOLD      =  1e-4  # Minimum voice-band energy (normalised)

# Expected propeller-noise power of _model_propeller_noise() (0.5 + 0.15·E|N| +
# 0.08·E|N| + 0.05·E|N|, E|N| = sqrt(2/pi)). Used to turn a measured SNR into a
# range estimate without looking at the true source position.
_NOMINAL_PROP_NOISE = 0.5 + (0.15 + 0.08 + 0.05) * math.sqrt(2.0 / math.pi)
_NOMINAL_RESIDUAL_NOISE = _NOMINAL_PROP_NOISE * 10 ** (-GHDSS_SUPPRESSION_DB_MEAN / 10.0)


# ── Data Container ─────────────────────────────────────────────────────────────
@dataclass
class AudioFrame:
    """Single-step acoustic snapshot after the full processing pipeline."""
    snr_db:          float = -99.0   # Post-GHDSS signal-to-noise ratio (dB)
    doa_angle_rad:   float =   0.0   # MUSIC estimated DoA bearing (rad, NED)
    vad_active:      bool  = False   # True → voice activity confirmed
    energy_voice:    float =   0.0   # Normalised voice-band energy
    energy_noise:    float =   0.0   # Residual propeller noise energy
    distance_est:    float = 999.0   # Range estimated from received level (m); NOT ground truth
    confidence:      float =   0.0   # Combined pipeline confidence [0–1]
    ghdss_gain_db:   float =   0.0   # Actual GHDSS suppression achieved (dB)
    prop_noise_raw:  float =   0.0   # Pre-GHDSS propeller noise power


# ══════════════════════════════════════════════════════════════════════════════
class AudioSimulator:
    """
    Full software simulation of a UAV-mounted 4-channel microphone array
    running the GHDSS → MUSIC → VAD processing chain.

    Usage
    -----
    audio = AudioSimulator(acoustic_radius=40.0, noise_std_deg=5.0)
    audio.set_survivor_position(sx, sy)
    detected, doa = audio.detect_doa(uav_x, uav_y)
    if detected:
        snippet = audio.get_audio_snippet()   # for rescue package
        snr     = audio.get_snr_db()
    """

    def __init__(self, acoustic_radius: float = 40.0, noise_std_deg: float = 5.0):
        """
        Parameters
        ----------
        acoustic_radius : float
            Maximum range (m) at which the survivor's cry is detectable above
            the noise floor after GHDSS suppression.
        noise_std_deg : float
            One-sigma standard deviation of the MUSIC DoA estimation error
            under nominal conditions (SNR ≈ 20 dB). Error scales up at low SNR.
        """
        self.acoustic_radius    = acoustic_radius
        self.noise_std_rad_base = math.radians(noise_std_deg)
        # Source level (received power at 1 m, in the model's normalised units).
        # TEMPORARY CALIBRATION (WP-0): chosen so that, at nominal propeller
        # noise, the post-GHDSS SNR falls to the VAD threshold exactly at
        # `acoustic_radius`. With the earlier implicit level of 1.0 the voice
        # was only detectable within ~3 m, so the stated radius was fictitious.
        # WP-2 replaces this model with calibrated dB SPL source/noise levels.
        self.source_level = (
            10 ** (VAD_SNR_THRESHOLD_DB / 10.0) * _NOMINAL_RESIDUAL_NOISE * acoustic_radius ** 2
        )
        self.survivor_positions: List[Tuple[float, float]] = []

        # Rolling pipeline state
        self._last_frame:    Optional[AudioFrame] = None
        self._frame_history: list                 = []   # latest 10 frames
        self._snr_smoothed:  float                = 0.0  # EMA-smoothed SNR

    # ── Public API ─────────────────────────────────────────────────────────────

    def set_survivor_positions(self, positions: List[Tuple[float, float]]) -> None:
        """Place multiple simulated acoustic sources (people calling for help)."""
        self.survivor_positions = [(float(x), float(y)) for x, y in positions]

    def add_survivor_position(self, x: float, y: float) -> None:
        """Add a single simulated acoustic source to the current list."""
        self.survivor_positions.append((float(x), float(y)))

    def detect_doa(self, uav_x: float, uav_y: float) -> Tuple[bool, float]:
        """
        Run the GHDSS → MUSIC → VAD pipeline for one timestep.

        Returns
        -------
        detected : bool
            True only when VAD confirms a human voice event.
        doa_angle_rad : float
            Estimated bearing to the sound source in [-π, π] (NED frame).
            0.0 if not detected.
        """
        frame               = self._run_pipeline(uav_x, uav_y)
        self._last_frame    = frame
        self._frame_history.append(frame)
        if len(self._frame_history) > 10:
            self._frame_history.pop(0)

        if frame.vad_active:
            return True, frame.doa_angle_rad
        return False, 0.0

    def get_range_estimate(self) -> float:
        """Source range (m) estimated from the last frame's SNR, or inf if nothing heard.

        Inverts the inverse-square model with the *nominal* noise level, so the
        estimate carries the frame's noise/GHDSS randomness like a real
        received-level range estimate would.
        """
        if self._last_frame is None or not self._last_frame.vad_active:
            return float("inf")
        return self._last_frame.distance_est

    def get_snr_db(self) -> float:
        """Post-GHDSS SNR of the most recent frame (dB). Returns -99 if no frame."""
        return self._last_frame.snr_db if self._last_frame else -99.0

    def vad_check(self) -> bool:
        """True if the most recent frame passed Voice Activity Detection."""
        return bool(self._last_frame.vad_active) if self._last_frame else False

    def get_audio_snippet(self) -> dict:
        """
        Serialisable dict representing the captured audio evidence.
        Included in the Rescue Package transmitted to the base station.
        """
        if self._last_frame is None:
            return {}
        f = self._last_frame
        return {
            "algorithm":         "GHDSS + MUSIC + VAD",
            "mic_array":         "4-channel · square · 0.10 m baseline",
            "sample_rate_hz":    SAMPLE_RATE,
            "snr_db":            round(f.snr_db,          2),
            "ghdss_gain_db":     round(f.ghdss_gain_db,   2),
            "doa_angle_deg":     round(math.degrees(f.doa_angle_rad), 1),
            "vad_active":        f.vad_active,
            "voice_band_energy": round(f.energy_voice,    6),
            "noise_residual":    round(f.energy_noise,    6),
            "distance_est_m":    round(f.distance_est,    1),
            "pipeline_confidence": round(f.confidence,   3),
        }

    def get_telemetry(self) -> dict:
        """Compact dict for real-time dashboard display."""
        if self._last_frame is None:
            return {"snr_db": -99, "doa_deg": 0, "vad": False, "confidence": 0}
        f = self._last_frame
        recent_snr = [fr.snr_db for fr in self._frame_history if fr.vad_active]
        return {
            "snr_db":      round(f.snr_db, 1),
            "doa_deg":     round(math.degrees(f.doa_angle_rad), 1),
            "vad":         f.vad_active,
            "confidence":  round(f.confidence, 3),
            "ghdss_db":    round(f.ghdss_gain_db, 1),
            "voice_energy": round(f.energy_voice, 6),
            "peak_snr_db": round(max(recent_snr, default=-99), 1),
        }

    # ── Internal Pipeline ───────────────────────────────────────────────────────

    def _run_pipeline(self, uav_x: float, uav_y: float) -> AudioFrame:
        """Execute the full 3-stage acoustic chain for one agent at one timestep."""
        frame = AudioFrame()

        if not self.survivor_positions:
            return frame

        # Find the nearest/strongest source to the UAV
        best_dist = float('inf')
        best_pos = None
        for sx, sy in self.survivor_positions:
            dist = math.hypot(sx - uav_x, sy - uav_y)
            if dist < best_dist:
                best_dist = dist
                best_pos = (sx, sy)

        if best_pos is None:
            return frame

        sx, sy = best_pos
        dx     = sx - uav_x
        dy     = sy - uav_y
        dist   = best_dist

        # ── Stage 0: Free-field signal power (inverse-square law) ───────────
        if dist > self.acoustic_radius:
            return frame  # Below noise floor — nothing detectable
        # Received power: source_level at 1 m, falls as 1/r²
        signal_power = self.source_level / max(dist ** 2, 0.25)

        # ── Stage 1: GHDSS — Propeller Noise Suppression ────────────────────
        prop_noise_raw      = self._model_propeller_noise()
        frame.prop_noise_raw = prop_noise_raw

        # Actual GHDSS gain this frame (Gaussian scatter around 12 dB)
        ghdss_gain_db        = GHDSS_SUPPRESSION_DB_MEAN + np.random.normal(0, GHDSS_SUPPRESSION_DB_STD)
        frame.ghdss_gain_db  = float(ghdss_gain_db)
        residual_noise       = prop_noise_raw * 10 ** (-ghdss_gain_db / 10.0)

        # Post-GHDSS SNR
        snr_linear  = signal_power / max(residual_noise, 1e-12)
        frame.snr_db = float(10.0 * math.log10(snr_linear + 1e-12))
        self._snr_smoothed = 0.7 * self._snr_smoothed + 0.3 * frame.snr_db
        # Range from received level: signal = S0/r² ⇒ r = sqrt(S0 / (SNR · noise_nominal))
        frame.distance_est = float(
            math.sqrt(self.source_level / max(snr_linear * _NOMINAL_RESIDUAL_NOISE, 1e-12)))

        # ── Stage 2: MUSIC — Direction of Arrival ───────────────────────────
        # Ground-truth bearing in NED frame
        true_bearing = math.atan2(dy, dx)

        # DoA noise scales inversely with SNR (higher SNR → sharper peak)
        # Below 3 dB SNR the algorithm cannot resolve direction reliably.
        snr_factor   = max(0.1, 1.0 - min(1.0, max(frame.snr_db, 0.0) / 30.0))
        doa_noise    = np.random.normal(0.0, self.noise_std_rad_base * snr_factor)

        estimated_doa          = (true_bearing + doa_noise + math.pi) % (2 * math.pi) - math.pi
        frame.doa_angle_rad    = float(estimated_doa)

        # ── Stage 3: VAD — Voice Activity Detection ──────────────────────────
        # Model frequency-selective attenuation: voice band (300–3400 Hz)
        # propagates further than propeller band (50–250 Hz).
        voice_fraction   = self._voice_band_fraction(dist)
        voice_energy     = signal_power * voice_fraction
        noise_energy     = residual_noise

        frame.energy_voice = float(voice_energy)
        frame.energy_noise = float(noise_energy)

        # VAD decision: energy threshold AND SNR threshold (ETSI EN 301 178)
        frame.vad_active = bool(
            voice_energy > VAD_ENERGY_THRESHOLD
            and frame.snr_db > VAD_SNR_THRESHOLD_DB
        )

        # ── Composite Confidence Score [0–1] ─────────────────────────────────
        proximity_score = max(0.0, 1.0 - dist / self.acoustic_radius)
        snr_score       = min(1.0, max(0.0, frame.snr_db) / 20.0)
        vad_score       = 1.0 if frame.vad_active else 0.2
        frame.confidence = float(proximity_score * snr_score * vad_score)

        return frame

    # ── Helper Models ───────────────────────────────────────────────────────────

    def _model_propeller_noise(self) -> float:
        """
        Simulate propeller noise power using a quadrotor acoustic model.
        Combines: steady-state blade-pass frequency + random amplitude modulation
        due to rotor imbalance + motor harmonic peaks.

        Reference: Intaratep et al., "Experimental Study of Quadcopter Acoustics,"
                   AIAA SciTech 2016.
        """
        # Blade-pass fundamental (steady SPL ~75 dB at 1 m → linear power ≈ 1.0)
        fundamental   = 0.50
        # Amplitude modulation: ±15% at randomly varying frequency
        am_component  = 0.15 * abs(np.random.normal(0.0, 1.0))
        # Higher harmonic peaks (2×, 3× blade pass) — smaller magnitude
        harmonics     = 0.08 * abs(np.random.normal(0.0, 1.0))
        # Gaussian blade noise (turbulence, tip vortex interaction)
        blade_noise   = abs(np.random.normal(0.0, 0.05))
        return fundamental + am_component + harmonics + blade_noise

    def _voice_band_fraction(self, distance: float) -> float:
        """
        Fraction of received signal power in the human voice band (300–3400 Hz).

        High-frequency components of human distress signals (1–4 kHz) attenuate
        faster with distance due to atmospheric absorption (ISO 9613-1).
        At close range, ~65% of energy is in the voice band.
        At max range (40 m), voice fraction drops to ~40%.
        """
        base_fraction   = 0.65
        air_absorption  = max(0.0, 1.0 - distance * 0.007)   # ~3.5 dB/40 m selective
        return base_fraction * air_absorption

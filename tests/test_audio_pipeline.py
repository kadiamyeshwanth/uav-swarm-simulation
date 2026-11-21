"""Unit tests for the audio DSP: synthesis, VAD, MUSIC DoA."""

import math

import numpy as np
import pytest

from swarmsar.perception.audio.doa import MusicDoA, angle_error_deg
from swarmsar.perception.audio.pipeline import analyze
from swarmsar.perception.audio.signals import (FS, MIC_POSITIONS, SOUND_SPEED, Source,
                                               frame_labels, synthesize_scene)
from swarmsar.perception.audio.vad import FRAME_LEN, VoiceActivityDetector, stft

N = FS  # 1 s


@pytest.fixture
def rng():
    return np.random.default_rng(2024)


# ── synthesis ────────────────────────────────────────────────────────────────

def test_requested_snr_is_realised(rng):
    for snr in (-5.0, 10.0, 30.0):
        sc = synthesize_scene(N, [Source(0.3, 20.0)], rng, snr_db=snr)
        assert abs(sc.snr_db - snr) < 0.05


def test_inter_mic_delays_match_geometry(rng):
    """Speech component: mic 0 (front-left) leads mic 2 (rear-left) for a source at +x."""
    sc = synthesize_scene(N, [Source(0.0, 30.0)], rng, ego_power=0.0, white_power=1e-12,
                          mic_pos_std=0.0, mic_gain_db_std=0.0)
    s0, s2 = sc.speech[0], sc.speech[2]
    xc = np.fft.irfft(np.fft.rfft(s0, 2 * N) * np.conj(np.fft.rfft(s2, 2 * N)))
    lag = np.argmax(np.r_[xc[-20:], xc[:21]]) - 20     # samples s0 lags s2
    expected = -(MIC_POSITIONS[0, 0] - MIC_POSITIONS[2, 0]) / SOUND_SPEED * FS   # ~ -4.7
    assert abs(lag - expected) <= 1.0


def test_ego_noise_has_blade_pass_peak(rng):
    rotor = 100.0                                      # rev/s -> BPF 200 Hz
    sc = synthesize_scene(N, [], rng, rotor_hz=rotor, white_power=1e-6)
    spec = np.abs(np.fft.rfft(sc.noise[0])) ** 2
    f = np.fft.rfftfreq(N, 1 / FS)
    low = (f > 50) & (f < 600)
    peak = f[low][np.argmax(spec[low])]
    assert abs(peak - 2 * rotor) < 10.0


def test_frame_labels():
    act = np.zeros(4 * FRAME_LEN, bool)
    act[FRAME_LEN:FRAME_LEN + 400] = True               # 78 % of frame 1
    act[2 * FRAME_LEN:2 * FRAME_LEN + 100] = True       # 20 % of frame 2
    assert frame_labels(act).tolist() == [False, True, False, False]


# ── VAD ──────────────────────────────────────────────────────────────────────

def _vad_scores(rng, snr, trials=15):
    tp = fp = fn = 0
    for _ in range(trials):
        segs = [(4000, 9000), (12000, 15000)]          # known speech segments
        sc = synthesize_scene(N, [Source(rng.uniform(-np.pi, np.pi), 20.0)], rng,
                              rotor_hz=rng.uniform(80, 110), snr_db=snr, segments=[segs])
        lab = frame_labels(sc.active)
        act, _ = VoiceActivityDetector()(sc.x)
        act = act[:len(lab)]
        lab = lab[:len(act)]
        tp += int((act & lab).sum()); fp += int((act & ~lab).sum()); fn += int((~act & lab).sum())
    return tp / max(tp + fp, 1), tp / max(tp + fn, 1)


def test_vad_precision_recall_at_20db(rng):
    p, r = _vad_scores(rng, 20.0)
    assert p >= 0.95 and r >= 0.85, (p, r)


def test_vad_recall_drops_but_precision_holds_at_0db(rng):
    p, r = _vad_scores(rng, 0.0)
    assert p >= 0.9, p
    assert 0.2 < r < 0.95, r


def test_vad_noise_only_false_alarm_rate(rng):
    fa = tot = 0
    for _ in range(20):
        sc = synthesize_scene(N, [], rng, rotor_hz=rng.uniform(80, 110))
        act, _ = VoiceActivityDetector()(sc.x)
        fa += int(act.sum()); tot += act.size
    assert fa / tot < 0.02


# ── MUSIC ────────────────────────────────────────────────────────────────────

def test_music_on_ideal_plane_wave():
    """White-noise plane wave, no ego-noise: peak at the true azimuth."""
    rng = np.random.default_rng(0)
    music = MusicDoA()
    f = np.fft.rfftfreq(N, 1 / FS)
    for deg in (-135.0, -10.0, 45.0, 170.0):
        th = math.radians(deg)
        delay = -(MIC_POSITIONS @ np.array([math.cos(th), math.sin(th)])) / SOUND_SPEED
        S = np.fft.rfft(rng.standard_normal(N))
        x = np.fft.irfft(S[None] * np.exp(-2j * np.pi * f[None] * delay[:, None]), n=N)
        x += 0.01 * rng.standard_normal(x.shape)
        est, _, _ = music.estimate(stft(x, FRAME_LEN, FRAME_LEN // 4))
        assert angle_error_deg(est, th) <= 1.0


@pytest.mark.parametrize("method", ["gevd", "sevd"])
def test_doa_within_5deg_at_20db(rng, method):
    music = MusicDoA()
    errs = []
    for _ in range(30):
        th = rng.uniform(-np.pi, np.pi)
        sc = synthesize_scene(N, [Source(th, rng.uniform(5, 50))], rng,
                              rotor_hz=rng.uniform(80, 110), snr_db=20.0)
        res = analyze(sc.x, VoiceActivityDetector(), music, method=method)
        assert res.detected
        errs.append(angle_error_deg(res.doa, th))
    assert np.mean(errs) < 5.0 and np.max(errs) < 10.0, errs


def test_pipeline_reports_nothing_without_speech(rng):
    sc = synthesize_scene(N, [], rng)
    res = analyze(sc.x, VoiceActivityDetector(), MusicDoA())
    assert not res.detected and res.doa == 0.0

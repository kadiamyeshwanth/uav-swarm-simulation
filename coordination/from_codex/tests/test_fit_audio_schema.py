"""Exercise the fitter with synthetic CSVs written by the scenario evaluator."""

import math

import pytest

from scripts import eval_audio, fit_scenario_models


@pytest.fixture
def evaluator_csvs(tmp_path, monkeypatch):
    distances = [10, 20, 30]
    monkeypatch.setattr(eval_audio, "DISTANCES", distances)
    monkeypatch.setattr(fit_scenario_models.paths, "REPO_ROOT", tmp_path)
    monkeypatch.setenv("SWARMSAR_OUTPUT_DIR", str(tmp_path / "outputs"))
    out = tmp_path / "outputs" / "audio" / "scenarios"
    out.mkdir(parents=True)

    trial_rows = []
    summaries = []
    errors_by_scenario = {
        "night": {d: [1.0] * 20 for d in distances},
        "forest": {10: [6.0, 18.0] * 5, 20: [4.0, 12.0] * 4, 30: []},
    }
    for scenario, bins in errors_by_scenario.items():
        rows = []
        for distance, errors in bins.items():
            for trial in range(20):
                detected = trial < len(errors)
                error = errors[trial] if detected else math.nan
                rows.append({
                    "scenario": scenario,
                    "distance_m": distance,
                    "trial": trial,
                    "detected": int(detected),
                    "correct": int(detected and error <= eval_audio.CORRECT_DEG),
                    "err_deg": error,
                    "range_est_m": distance if detected else math.nan,
                    "snr_band_db_est": 0.0,
                    "vad_tp": int(detected),
                    "vad_fp": 0,
                    "vad_fn": int(not detected),
                    "speech_frames": 1,
                })
        per_distance, _ = eval_audio.summarise_scenario(rows, fa_rate=0.0)
        trial_rows.extend(rows)
        summaries.extend(per_distance)

    eval_audio.write_csv(out / "scenario_trials.csv", trial_rows)
    eval_audio.write_csv(out / "detection_vs_distance.csv", summaries)


def test_fitter_consumes_evaluator_csvs_for_one_scenario(evaluator_csvs, monkeypatch):
    sent_to_optimizer = []

    def record_fit(distance, successes, trials):
        sent_to_optimizer.append((list(distance), list(successes), list(trials)))
        return {}

    monkeypatch.setattr(fit_scenario_models, "fit_curve", record_fit)
    _, spread, _ = fit_scenario_models.audio_curves("forest")

    # A report with 18 degrees of error is still a detection. The all-miss
    # bin gives the curve 20 trials and supplies no measured angular spread.
    assert len(sent_to_optimizer) == 1
    distances, successes, trials = sent_to_optimizer[0]
    assert distances == [10, 20, 30]
    assert successes == pytest.approx([10, 8, 0])
    assert trials == [20, 20, 20]
    assert spread["distance_m"] == [10, 20]
    assert spread["sigma_deg"] == pytest.approx([
        math.sqrt((6**2 + 18**2) / 2),
        math.sqrt((4**2 + 12**2) / 2),
    ])

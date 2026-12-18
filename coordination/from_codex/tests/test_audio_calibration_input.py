"""Synthetic contract tests for the scenario audio evaluator-to-fitter handoff."""

import math

import pytest

from swarmsar.perception.audio.calibration_input import (
    AudioDistanceBin,
    doa_scale_table,
    read_scenario_trials,
)


_HEADER = "scenario,distance_m,trial,detected,correct,err_deg,range_est_m,speech_frames\n"


def _write(tmp_path, rows, header=_HEADER):
    path = tmp_path / "scenario_trials.csv"
    path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_scenario_isolation_and_exact_detection_denominator(tmp_path):
    path = _write(tmp_path, [
        "forest,25,0,0,0,nan,nan,3",
        "clear,10,0,1,1,1,10,8",
        "forest,10,0,1,1,3,10,8",
        "forest,10,1,1,0,30,12,6",
        "forest,10,2,0,0,,nan,4",
        "forest,20,0,1,1,4,22,10",
    ])

    bins = read_scenario_trials(path, "forest")
    assert bins == [
        AudioDistanceBin(10, 3, 2, math.sqrt((3**2 + 30**2) / 2)),
        AudioDistanceBin(20, 1, 1, 4),
        AudioDistanceBin(25, 1, 0, None),
    ]
    scales = doa_scale_table(bins)
    assert scales["distance_m"] == [10, 20]
    assert scales["detected_trials"] == [2, 1]
    assert scales["sigma_deg"] == [bins[0].doa_rmse_deg, 4]
    assert scales["missing_scale_distance_m"] == [25]
    assert read_scenario_trials(path, "clear") == [AudioDistanceBin(10, 1, 1, 1)]


def test_empty_error_support_fails_instead_of_creating_a_scale(tmp_path):
    path = _write(tmp_path, [
        "forest,10,0,0,0,nan,nan,3",
        "forest,20,0,0,0,nan,nan,3",
    ])
    bins = read_scenario_trials(path, "forest")
    assert [row.detected_trials for row in bins] == [0, 0]
    with pytest.raises(ValueError, match="two or more distances"):
        doa_scale_table(bins)


@pytest.mark.parametrize(("rows", "message"), [
    (["forest,10,0,1,1,5,7,3", "forest,10.0,0,0,0,nan,nan,1"], "duplicate trial"),
    (["forest,10,0,1,1,nan,7,3"], "finite absolute wrapped error"),
    (["forest,10,0,1,0,181,7,3"], "finite absolute wrapped error"),
    (["forest,10,0,0,0,0,7,3"], "nondetection must have no angular error"),
    (["forest,10,0,2,0,nan,7,3"], "detected flag"),
    (["night,10,0,1,1,5,7,3"], "no audio trials"),
])
def test_invalid_selected_input_is_rejected(tmp_path, rows, message):
    with pytest.raises(ValueError, match=message):
        read_scenario_trials(_write(tmp_path, rows), "forest")


def test_rejects_the_summary_csv_with_a_specific_schema_error(tmp_path):
    path = _write(tmp_path, ["forest,10,1.0,5.0"], header="scenario,distance_m,p_detect,doa_median_err_deg\n")
    with pytest.raises(ValueError, match="missing scenario trial columns"):
        read_scenario_trials(path, "forest")

"""Regression fixtures for the physical validity of bearing intersections."""

import math

import pytest

from swarmsar.fusion import localise_from_bearings


def test_one_positive_weight_cannot_determine_an_intersection():
    # The perpendicular second bearing has no influence on the estimate.
    with pytest.raises(ValueError):
        localise_from_bearings(
            [(0.0, 0.0), (5.0, -5.0)],
            [0.0, math.pi / 2],
            weights=[1.0, 0.0],
        )


def test_parallel_positive_weight_bearings_remain_degenerate():
    # The positive-weight bearings are on distinct parallel lines.
    # The ignored third bearing cannot give them a unique intersection.
    with pytest.raises(ValueError):
        localise_from_bearings(
            [(0.0, 0.0), (0.0, 2.0), (5.0, -5.0)],
            [0.0, 0.0, math.pi / 2],
            weights=[2.0, 3.0, 0.0],
        )


def test_intersection_behind_a_drone_is_not_a_valid_ray_solution():
    # The lines meet at (10, 0). Drone 2 points east from (10, 10)
    # in world NED, placing that intersection 10 m behind the drone.
    try:
        result = localise_from_bearings(
            [(0.0, 0.0), (10.0, 10.0)],
            [0.0, math.pi / 2],
        )
    except ValueError:
        return

    assert result.all_in_front, (
        f"Returned a nonphysical estimate {result.xy} with signed ranges {result.ranges} "
        f"and line residual {result.residual_rms}"
    )

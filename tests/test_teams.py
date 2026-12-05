"""Tests for court_map.teams, using synthetic solid-color crops."""

from __future__ import annotations

import math

import numpy as np
import pytest

from court_map.teams import (
    AssignedTeam,
    CropTooSmall,
    FloatArray,
    FloorColor,
    IdenticalColors,
    ImageArray,
    JerseyColor,
    NoFloorPixels,
    NoTeamMatch,
    TeamCentroids,
    TooFewPlayers,
    TorsoAllFloor,
    assign_team,
    estimate_floor_color,
    fit_team_centroids,
    floor_mask,
    jersey_color,
    to_lab,
    torso_region,
)

FLOOR_BGR = (110, 170, 210)  # light wood
RED_BGR = (0, 0, 200)
BLUE_BGR = (200, 0, 0)
FLOOR_TOLERANCE = 15.0
LINE_CENTROIDS = TeamCentroids(centroids=np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]]))


def _solid(bgr: tuple[int, int, int], height: int = 100, width: int = 40) -> ImageArray:
    return np.full((height, width, 3), bgr, dtype=np.uint8)


def _lab(bgr: tuple[int, int, int]) -> FloatArray:
    return np.asarray(to_lab(_solid(bgr, 1, 1))[0, 0], dtype=np.float64)


def _player_on_floor(jersey_bgr: tuple[int, int, int]) -> ImageArray:
    """A crop of floor with the jersey covering only the center columns."""
    crop = _solid(FLOOR_BGR)
    crop[:, 15:25] = jersey_bgr
    return crop


def _centroids(colors: FloatArray) -> TeamCentroids:
    result = fit_team_centroids(colors, seed=0)
    assert isinstance(result, TeamCentroids)
    return result


FLOOR_LAB = _lab(FLOOR_BGR)


def test_to_lab_shape_and_range() -> None:
    lab = to_lab(_solid(RED_BGR, 4, 5))
    assert lab.shape == (4, 5, 3)
    assert lab.min() >= 0 and lab.max() <= 255


def test_to_lab_empty_image() -> None:
    assert to_lab(np.zeros((0, 4, 3), dtype=np.uint8)).shape == (0, 4, 3)


def test_to_lab_wrong_format_is_programming_error() -> None:
    with pytest.raises(ValueError, match="BGR uint8"):
        to_lab(np.zeros((4, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="BGR uint8"):
        to_lab(np.zeros((4, 4, 3), dtype=np.float32))


def test_estimate_floor_color_ignores_player_boxes() -> None:
    frame = _solid(FLOOR_BGR, 200, 200)
    frame[50:150, 50:90] = RED_BGR
    result = estimate_floor_color(frame, [(50, 50, 90, 150)])
    assert isinstance(result, FloorColor)
    assert result.lab == pytest.approx(FLOOR_LAB)


def test_estimate_floor_color_no_boxes() -> None:
    result = estimate_floor_color(_solid(FLOOR_BGR), [])
    assert isinstance(result, FloorColor)
    assert result.lab == pytest.approx(FLOOR_LAB)


def test_estimate_floor_color_fully_covered_frame() -> None:
    assert estimate_floor_color(_solid(FLOOR_BGR, 10, 10), [(0, 0, 10, 10)]) == NoFloorPixels()


def test_estimate_floor_color_empty_frame() -> None:
    assert estimate_floor_color(np.zeros((0, 0, 3), dtype=np.uint8), []) == NoFloorPixels()


def test_floor_mask_marks_floor_only() -> None:
    mask = floor_mask(to_lab(_player_on_floor(RED_BGR)), FLOOR_LAB, FLOOR_TOLERANCE)
    assert mask[:, :15].all() and not mask[:, 15:25].any()


def test_floor_mask_zero_tolerance_exact_match() -> None:
    assert floor_mask(to_lab(_solid(FLOOR_BGR, 2, 2)), FLOOR_LAB, 0.0).all()


def test_floor_mask_negative_tolerance_matches_nothing() -> None:
    assert not floor_mask(to_lab(_solid(FLOOR_BGR, 2, 2)), FLOOR_LAB, -1.0).any()


def test_torso_region_bounds() -> None:
    assert torso_region(_solid(RED_BGR, 100, 40)).shape == (35, 20, 3)


def test_torso_region_tiny_crop_is_empty() -> None:
    assert torso_region(_solid(RED_BGR, 1, 1)).size == 0


def test_jersey_color_removes_floor() -> None:
    result = jersey_color(_player_on_floor(RED_BGR), FLOOR_LAB, FLOOR_TOLERANCE)
    assert isinstance(result, JerseyColor)
    assert result.lab == pytest.approx(_lab(RED_BGR))


def test_jersey_color_all_floor() -> None:
    assert jersey_color(_solid(FLOOR_BGR), FLOOR_LAB, FLOOR_TOLERANCE) == TorsoAllFloor()


def test_jersey_color_tiny_crop() -> None:
    assert jersey_color(_solid(RED_BGR, 1, 1), FLOOR_LAB, FLOOR_TOLERANCE) == CropTooSmall(height_px=1, width_px=1)


def test_fit_team_centroids_separates_red_and_blue() -> None:
    colors = np.array([_lab(RED_BGR)] * 5 + [_lab(BLUE_BGR)] * 5)
    expected = sorted([_lab(RED_BGR), _lab(BLUE_BGR)], key=lambda c: float(c[0]))
    assert _centroids(colors).centroids == pytest.approx(np.array(expected))


def test_fit_team_centroids_order_independent_of_input_order() -> None:
    red_first = np.array([_lab(RED_BGR)] * 3 + [_lab(BLUE_BGR)] * 3)
    assert _centroids(red_first).centroids == pytest.approx(_centroids(red_first[::-1]).centroids)


def test_fit_team_centroids_two_colors_minimum() -> None:
    assert _centroids(np.array([_lab(RED_BGR), _lab(BLUE_BGR)])).centroids.shape == (2, 3)


def test_fit_team_centroids_one_color() -> None:
    assert fit_team_centroids(np.array([_lab(RED_BGR)]), seed=0) == TooFewPlayers(count=1, required=2)


def test_fit_team_centroids_no_colors() -> None:
    assert fit_team_centroids(np.zeros((0, 3)), seed=0) == TooFewPlayers(count=0, required=2)


def test_fit_team_centroids_identical_colors() -> None:
    assert fit_team_centroids(np.array([_lab(RED_BGR)] * 4), seed=0) == IdenticalColors()


def test_fit_team_centroids_bad_shape_is_programming_error() -> None:
    with pytest.raises(ValueError, match="shape"):
        fit_team_centroids(np.zeros((4, 2)), seed=0)


def test_assign_team_nearest_centroid() -> None:
    assert assign_team(np.array([10.0, 0.0, 0.0]), LINE_CENTROIDS, 30.0) == AssignedTeam(team=0, distance=10.0)
    assert assign_team(np.array([90.0, 0.0, 0.0]), LINE_CENTROIDS, 30.0) == AssignedTeam(team=1, distance=10.0)


def test_assign_team_infinite_cutoff_always_assigns() -> None:
    assert assign_team(np.array([1000.0, 0.0, 0.0]), LINE_CENTROIDS, math.inf) == AssignedTeam(team=1, distance=900.0)


def test_assign_team_too_far() -> None:
    result = assign_team(np.array([50.0, 0.0, 0.0]), LINE_CENTROIDS, 30.0)
    assert result == NoTeamMatch(nearest_distance=50.0, max_distance=30.0)


def test_assign_team_boundary_distance_included() -> None:
    assert assign_team(np.array([30.0, 0.0, 0.0]), LINE_CENTROIDS, 30.0) == AssignedTeam(team=0, distance=30.0)


def test_assign_team_zero_max_distance_matches_only_exact() -> None:
    assert assign_team(np.zeros(3), LINE_CENTROIDS, 0.0) == AssignedTeam(team=0, distance=0.0)
    assert isinstance(assign_team(np.array([1.0, 0.0, 0.0]), LINE_CENTROIDS, 0.0), NoTeamMatch)


def test_locked_centroids_do_not_flip_on_later_frames() -> None:
    centroids = _centroids(np.array([_lab(RED_BGR)] * 5 + [_lab(BLUE_BGR)] * 5))
    red = assign_team(_lab(RED_BGR), centroids, max_distance=40.0)
    blue = assign_team(_lab(BLUE_BGR), centroids, max_distance=40.0)
    assert isinstance(red, AssignedTeam) and isinstance(blue, AssignedTeam)
    assert red.team != blue.team
    # Later frame: lighting shifts the red jersey slightly; it must keep its team.
    shifted_red = assign_team(_lab(RED_BGR) + np.array([8.0, -5.0, 3.0]), centroids, max_distance=40.0)
    assert isinstance(shifted_red, AssignedTeam) and shifted_red.team == red.team

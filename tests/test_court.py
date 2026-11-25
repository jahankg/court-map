"""Tests for court_map.court."""

from __future__ import annotations

import pytest

from court_map.court import COURT_LENGTH_FT, COURT_WIDTH_FT, LANDMARKS_FT, mirror_to_right


def test_mirror_to_right_moves_baseline_to_far_baseline() -> None:
    assert mirror_to_right((0.0, 10.0)) == (94.0, 10.0)


def test_mirror_to_right_keeps_half_court_point() -> None:
    assert mirror_to_right((47.0, 25.0)) == (47.0, 25.0)


def test_mirror_twice_is_identity() -> None:
    assert mirror_to_right(mirror_to_right((19.0, 17.0))) == (19.0, 17.0)


def test_all_landmarks_lie_on_court() -> None:
    for name, (x, y) in LANDMARKS_FT.items():
        assert 0.0 <= x <= COURT_LENGTH_FT, name
        assert 0.0 <= y <= COURT_WIDTH_FT, name


def test_known_nba_landmarks() -> None:
    assert LANDMARKS_FT["left_free_throw_near"] == (19.0, 17.0)
    assert LANDMARKS_FT["left_free_throw_far"] == (19.0, 33.0)
    assert LANDMARKS_FT["right_lane_baseline_near"] == (94.0, 17.0)
    assert LANDMARKS_FT["left_three_top_of_arc"] == pytest.approx((29.0, 25.0))


def test_both_halves_have_equal_landmark_counts() -> None:
    left = [n for n in LANDMARKS_FT if n.startswith("left_")]
    right = [n for n in LANDMARKS_FT if n.startswith("right_")]
    assert len(left) == len(right) == 14

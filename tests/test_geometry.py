"""Tests for court_map.geometry, using homographies with known answers."""

from __future__ import annotations

import numpy as np
import pytest

from court_map.geometry import (
    CollinearPoints,
    CourtPoints,
    FloatArray,
    HomographyFit,
    MismatchedCounts,
    NoPoints,
    PointsOnHorizon,
    ReprojectionError,
    TooFewPoints,
    fit_homography,
    foot_point,
    is_on_court,
    pixel_to_court,
    reprojection_error_ft,
)

SQUARE_PX = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]])

# A perspective map with a nonzero bottom row, so the test covers real projective division.
KNOWN_H = np.array([[0.5, 0.1, 3.0], [0.05, 0.4, 2.0], [0.001, 0.002, 1.0]])


def _apply(h: FloatArray, points: FloatArray) -> FloatArray:
    homogeneous = np.hstack([points, np.ones((len(points), 1))]) @ h.T
    return np.asarray(homogeneous[:, :2] / homogeneous[:, 2:3], dtype=np.float64)


def _fit_matrix(pixels: FloatArray, court: FloatArray) -> FloatArray:
    result = fit_homography(pixels, court)
    assert isinstance(result, HomographyFit)
    return result.matrix


def _court_points(h: FloatArray, pixels: FloatArray) -> FloatArray:
    result = pixel_to_court(h, pixels)
    assert isinstance(result, CourtPoints)
    return result.points


def test_fit_identity() -> None:
    assert _fit_matrix(SQUARE_PX, SQUARE_PX) == pytest.approx(np.eye(3), abs=1e-9)


def test_fit_pure_scale() -> None:
    assert _fit_matrix(SQUARE_PX, SQUARE_PX * 0.1) == pytest.approx(np.diag([0.1, 0.1, 1.0]), abs=1e-9)


def test_fit_recovers_known_perspective_homography() -> None:
    pixels = np.array([[0, 0], [640, 0], [640, 360], [0, 360], [320, 180]], dtype=float)
    assert _fit_matrix(pixels, _apply(KNOWN_H, pixels)) == pytest.approx(KNOWN_H, abs=1e-6)


def test_fit_maps_paint_corners_to_feet_with_origin_on_horizon() -> None:
    # These corners put pixel (0, 0) on the horizon, so H[2, 2] is 0 and must not be divided by.
    paint_px = np.array([[400, 600], [700, 600], [650, 400], [450, 400]], dtype=float)
    paint_ft = np.array([[0, 17], [0, 33], [19, 33], [19, 17]], dtype=float)
    h = _fit_matrix(paint_px, paint_ft)
    assert _court_points(h, paint_px) == pytest.approx(paint_ft, abs=1e-6)


def test_fit_too_few_points() -> None:
    assert fit_homography(SQUARE_PX[:3], SQUARE_PX[:3]) == TooFewPoints(count=3, required=4)


def test_fit_zero_points() -> None:
    assert fit_homography(np.zeros((0, 2)), np.zeros((0, 2))) == TooFewPoints(count=0, required=4)


def test_fit_mismatched_counts() -> None:
    result = fit_homography(SQUARE_PX, np.vstack([SQUARE_PX, [[5.0, 5.0]]]))
    assert result == MismatchedCounts(pixel_count=4, court_count=5)


def test_fit_collinear_pixel_points() -> None:
    line = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=float)
    assert fit_homography(line, SQUARE_PX) == CollinearPoints(point_set="pixel_points")


def test_fit_collinear_court_points() -> None:
    assert fit_homography(SQUARE_PX, np.ones((4, 2))) == CollinearPoints(point_set="court_points")


def test_fit_bad_shape_and_nan_are_programming_errors() -> None:
    with pytest.raises(ValueError, match="shape"):
        fit_homography(np.zeros((4, 3)), SQUARE_PX)
    with pytest.raises(ValueError, match="NaN"):
        fit_homography(np.full((4, 2), np.nan), SQUARE_PX)


def test_pixel_to_court_matches_known_answer() -> None:
    points = np.array([[10.0, 20.0], [300.0, 150.0]])
    assert _court_points(KNOWN_H, points) == pytest.approx(_apply(KNOWN_H, points))


def test_pixel_to_court_empty_input() -> None:
    assert _court_points(np.eye(3), np.zeros((0, 2))).shape == (0, 2)


def test_pixel_to_court_round_trip_with_inverse() -> None:
    points = np.array([[12.0, 34.0], [250.0, 80.0]])
    assert _court_points(np.linalg.inv(KNOWN_H), _court_points(KNOWN_H, points)) == pytest.approx(points)


def test_pixel_to_court_reports_horizon_points() -> None:
    h = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0.01, 1.0]])  # y = -100 maps to infinity
    points = np.array([[5.0, 3.0], [5.0, -100.0], [9.0, -100.0]])
    assert pixel_to_court(h, points) == PointsOnHorizon(indices=(1, 2))


def test_pixel_to_court_non_3x3_is_programming_error() -> None:
    with pytest.raises(ValueError, match="3x3"):
        pixel_to_court(np.eye(2), SQUARE_PX)


def test_foot_point_is_bottom_center() -> None:
    assert foot_point((100.0, 50.0, 140.0, 250.0)) == (120.0, 250.0)


def test_foot_point_zero_size_box() -> None:
    assert foot_point((5.0, 5.0, 5.0, 5.0)) == (5.0, 5.0)


def test_foot_point_corners_in_reverse_order() -> None:
    assert foot_point((140.0, 250.0, 100.0, 50.0)) == (120.0, 250.0)


def test_reprojection_error_zero_for_exact_fit() -> None:
    assert reprojection_error_ft(np.eye(3), SQUARE_PX, SQUARE_PX) == ReprojectionError(mean_ft=0.0)


def test_reprojection_error_known_offset() -> None:
    result = reprojection_error_ft(np.eye(3), SQUARE_PX, SQUARE_PX + [3.0, 4.0])
    assert isinstance(result, ReprojectionError)
    assert result.mean_ft == pytest.approx(5.0)


def test_reprojection_error_no_points() -> None:
    assert reprojection_error_ft(np.eye(3), np.zeros((0, 2)), np.zeros((0, 2))) == NoPoints()


def test_reprojection_error_mismatched_counts() -> None:
    result = reprojection_error_ft(np.eye(3), SQUARE_PX, SQUARE_PX[:2])
    assert result == MismatchedCounts(pixel_count=4, court_count=2)


def test_reprojection_error_horizon_point() -> None:
    h = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0.01, 1.0]])
    result = reprojection_error_ft(h, np.array([[0.0, -100.0]]), np.zeros((1, 2)))
    assert result == PointsOnHorizon(indices=(0,))


@pytest.mark.parametrize(
    ("x", "y", "margin", "expected"),
    [
        (47.0, 25.0, 0.0, True),
        (0.0, 0.0, 0.0, True),
        (94.0, 50.0, 0.0, True),
        (-0.1, 25.0, 0.0, False),
        (-2.0, 25.0, 3.0, True),
        (47.0, 53.1, 3.0, False),
        (1.0, 25.0, -2.0, False),  # negative margin shrinks the court
        (47.0, 25.0, -2.0, True),
    ],
)
def test_is_on_court(x: float, y: float, margin: float, expected: bool) -> None:
    assert is_on_court(x, y, margin) is expected

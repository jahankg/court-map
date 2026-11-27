"""Pure geometry: homography fitting and pixel-to-court transforms.

Pixel points are (x_px, y_px) in image coordinates. Court points are
(x_ft, y_ft) in the frame defined in ``court_map.court``. Arrays of points
have shape (N, 2).

Failures that depend on the data (too few points, collinear points, a point
on the horizon) come back as result variants. Wrongly shaped or non-finite
arrays are programming errors and raise ``ValueError``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from court_map.court import COURT_LENGTH_FT, COURT_WIDTH_FT

FloatArray = NDArray[np.float64]
PointSet = Literal["pixel_points", "court_points"]

MIN_HOMOGRAPHY_POINTS: int = 4
_HORIZON_EPSILON: float = 1e-12  # |w| below this means the point maps to infinity
_COLLINEAR_TOLERANCE: float = 1e-9  # smallest singular value ratio for "not on one line"


@dataclass(frozen=True)
class HomographyFit:
    """A fitted pixel-to-court homography.

    Attributes:
        matrix: 3x3 matrix mapping pixels to feet.
    """

    matrix: FloatArray


@dataclass(frozen=True)
class TooFewPoints:
    """Fewer correspondences were given than a homography needs.

    Attributes:
        count: Points given.
        required: Points needed (4).
    """

    count: int
    required: int


@dataclass(frozen=True)
class MismatchedCounts:
    """The pixel and court point sets have different lengths.

    Attributes:
        pixel_count: Number of pixel points.
        court_count: Number of court points.
    """

    pixel_count: int
    court_count: int


@dataclass(frozen=True)
class CollinearPoints:
    """All points of one set lie on a single line, so they do not fix a plane.

    Attributes:
        point_set: Which set is collinear.
    """

    point_set: PointSet


@dataclass(frozen=True)
class FitFailed:
    """OpenCV returned no homography for points that passed every other check."""


type HomographyResult = HomographyFit | TooFewPoints | MismatchedCounts | CollinearPoints | FitFailed


@dataclass(frozen=True)
class CourtPoints:
    """Pixel points mapped onto the court.

    Attributes:
        points: Court points, shape (N, 2), feet.
    """

    points: FloatArray


@dataclass(frozen=True)
class PointsOnHorizon:
    """Some pixel points lie on the image's horizon line and have no court position.

    Attributes:
        indices: Indices of the offending input points.
    """

    indices: tuple[int, ...]


type CourtPointsResult = CourtPoints | PointsOnHorizon


@dataclass(frozen=True)
class ReprojectionError:
    """Mean distance between mapped pixel points and their true court points.

    Attributes:
        mean_ft: Mean Euclidean error, feet.
    """

    mean_ft: float


@dataclass(frozen=True)
class NoPoints:
    """No points were given, so there is nothing to measure."""


type ReprojectionResult = ReprojectionError | NoPoints | MismatchedCounts | PointsOnHorizon


def _as_points(points: NDArray[np.floating], name: str) -> FloatArray:
    """Convert an array of 2D points to float64 after checking it is well-formed.

    Args:
        points: Array of shape (N, 2).
        name: Argument name used in the error message.

    Returns:
        The points as a float64 array of shape (N, 2).

    Raises:
        ValueError: Programming error: the array is not shaped (N, 2) or holds NaN/inf.
    """
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return array


def _is_collinear(points: FloatArray) -> bool:
    """Return True if all points lie on a single line (or coincide).

    Args:
        points: Array of shape (N, 2).

    Returns:
        True when the centered points have rank below 2.
    """
    centered = points - points.mean(axis=0)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    return bool(singular_values[0] == 0 or singular_values[1] / singular_values[0] < _COLLINEAR_TOLERANCE)


def fit_homography(pixel_points: NDArray[np.floating], court_points: NDArray[np.floating]) -> HomographyResult:
    """Fit the 3x3 homography that maps pixel points to court points.

    Uses a least-squares fit over all points (no outlier rejection), so every
    correspondence must be correct.

    Args:
        pixel_points: Image points, shape (N, 2), pixels.
        court_points: Matching court points, shape (N, 2), feet.

    Returns:
        HomographyFit with the matrix, normalized so H[2, 2] == 1 unless pixel
        (0, 0) lies on the horizon, where H[2, 2] is 0 and H is left unscaled.
        MismatchedCounts if the two sets differ in length.
        TooFewPoints if fewer than 4 points are given.
        CollinearPoints if either set lies on one line.
        FitFailed if OpenCV finds no homography.

    Raises:
        ValueError: Programming error: an array is not shaped (N, 2) or holds NaN/inf.
    """
    pixels = _as_points(pixel_points, "pixel_points")
    court = _as_points(court_points, "court_points")
    if pixels.shape[0] != court.shape[0]:
        return MismatchedCounts(pixel_count=pixels.shape[0], court_count=court.shape[0])
    if pixels.shape[0] < MIN_HOMOGRAPHY_POINTS:
        return TooFewPoints(count=pixels.shape[0], required=MIN_HOMOGRAPHY_POINTS)
    if _is_collinear(pixels):
        return CollinearPoints(point_set="pixel_points")
    if _is_collinear(court):
        return CollinearPoints(point_set="court_points")
    homography, _ = cv2.findHomography(pixels, court, method=0)
    if homography is None:
        return FitFailed()
    scale = (
        homography[2, 2] if abs(homography[2, 2]) > _HORIZON_EPSILON else 1.0
    )  # 0 when pixel (0,0) is on the horizon
    return HomographyFit(matrix=np.asarray(homography / scale, dtype=np.float64))


def pixel_to_court(homography: FloatArray, pixel_points: NDArray[np.floating]) -> CourtPointsResult:
    """Map pixel points to court points with a homography.

    Args:
        homography: 3x3 matrix mapping pixels to feet.
        pixel_points: Image points, shape (N, 2), pixels. N may be 0.

    Returns:
        CourtPoints, shape (N, 2), feet.
        PointsOnHorizon listing every point that maps to infinity.

    Raises:
        ValueError: Programming error: the homography is not 3x3, or the points
            are not shaped (N, 2) or hold NaN/inf.
    """
    if homography.shape != (3, 3):
        raise ValueError(f"homography must be 3x3, got {homography.shape}")
    pixels = _as_points(pixel_points, "pixel_points")
    homogeneous = np.hstack([pixels, np.ones((pixels.shape[0], 1))]) @ homography.T
    weights = homogeneous[:, 2:3]
    on_horizon = np.flatnonzero(np.abs(weights[:, 0]) < _HORIZON_EPSILON)
    if on_horizon.size:
        return PointsOnHorizon(indices=tuple(int(i) for i in on_horizon))
    return CourtPoints(points=np.asarray(homogeneous[:, :2] / weights, dtype=np.float64))


def foot_point(box: tuple[float, float, float, float]) -> tuple[float, float]:
    """Return the bottom-center of a bounding box, where a player's feet touch the floor.

    Corners may be given in either order; the box is normalized first.

    Args:
        box: Two opposite corners (x1, y1, x2, y2) in pixels, y growing downward.

    Returns:
        (x_px, y_px) of the bottom-center.
    """
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, max(y1, y2))


def reprojection_error_ft(
    homography: FloatArray,
    pixel_points: NDArray[np.floating],
    court_points: NDArray[np.floating],
) -> ReprojectionResult:
    """Measure how far mapped pixel points land from their true court points.

    Args:
        homography: 3x3 matrix mapping pixels to feet.
        pixel_points: Image points, shape (N, 2), pixels.
        court_points: True court points, shape (N, 2), feet.

    Returns:
        ReprojectionError with the mean Euclidean error in feet.
        NoPoints if both sets are empty.
        MismatchedCounts if the sets differ in length.
        PointsOnHorizon if a pixel point maps to infinity.

    Raises:
        ValueError: Programming error: bad array shapes, NaN/inf, or a non-3x3 homography.
    """
    court = _as_points(court_points, "court_points")
    pixels = _as_points(pixel_points, "pixel_points")
    if pixels.shape[0] != court.shape[0]:
        return MismatchedCounts(pixel_count=pixels.shape[0], court_count=court.shape[0])
    if court.shape[0] == 0:
        return NoPoints()
    match pixel_to_court(homography, pixels):
        case CourtPoints(points=mapped):
            return ReprojectionError(mean_ft=float(np.linalg.norm(mapped - court, axis=1).mean()))
        case PointsOnHorizon() as failure:
            return failure


def is_on_court(x_ft: float, y_ft: float, margin_ft: float = 0.0) -> bool:
    """Return True if a court point lies inside the court, grown by a margin.

    Args:
        x_ft: Position along the court length, feet.
        y_ft: Position across the court width, feet.
        margin_ft: Distance added outside every boundary, feet. A negative
            margin shrinks the court inward instead.

    Returns:
        True when -margin <= x <= 94 + margin and -margin <= y <= 50 + margin.
    """
    return (-margin_ft <= x_ft <= COURT_LENGTH_FT + margin_ft) and (-margin_ft <= y_ft <= COURT_WIDTH_FT + margin_ft)

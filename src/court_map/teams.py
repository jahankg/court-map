"""Split players into two teams by jersey color.

Colors are in OpenCV's 8-bit Lab space: each channel is 0-255, with L scaled
from 0-100 and a, b offset by 128. Distances between colors are Euclidean in
that space ("Lab units"). Crops and frames are BGR uint8 images, as OpenCV
reads them.

Team centroids are fit once (on frame 1) and then held fixed, so team 0 and
team 1 never swap during a clip.

Failures that depend on the data come back as result variants. Images that
are not BGR uint8, or color arrays of the wrong shape, are programming errors
and raise ``ValueError``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import KMeans

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
ImageArray = NDArray[np.uint8]
Team = Literal[0, 1]

TEAM_COUNT: int = 2
LAB_CHANNELS: int = 3
TORSO_TOP_FRACTION: float = 0.2  # skip the head
TORSO_BOTTOM_FRACTION: float = 0.55  # stop above the shorts
TORSO_SIDE_FRACTION: float = 0.25  # trim arms and background at each side
KMEANS_RESTARTS: int = 10


@dataclass(frozen=True)
class FloorColor:
    """The estimated court floor color.

    Attributes:
        lab: Color, shape (3,), Lab units.
    """

    lab: FloatArray


@dataclass(frozen=True)
class NoFloorPixels:
    """Player boxes covered the whole frame, leaving no floor to sample."""


type FloorColorResult = FloorColor | NoFloorPixels


@dataclass(frozen=True)
class JerseyColor:
    """A player's jersey color.

    Attributes:
        lab: Color, shape (3,), Lab units.
    """

    lab: FloatArray


@dataclass(frozen=True)
class CropTooSmall:
    """The crop is too small to contain a torso region.

    Attributes:
        height_px: Crop height, pixels.
        width_px: Crop width, pixels.
    """

    height_px: int
    width_px: int


@dataclass(frozen=True)
class TorsoAllFloor:
    """Every torso pixel matched the floor color, so no jersey was visible."""


type JerseyColorResult = JerseyColor | CropTooSmall | TorsoAllFloor


@dataclass(frozen=True)
class TeamCentroids:
    """Locked team colors, darker team first.

    Attributes:
        centroids: Shape (2, 3), Lab units, sorted by L ascending.
    """

    centroids: FloatArray


@dataclass(frozen=True)
class TooFewPlayers:
    """Fewer jersey colors were given than there are teams.

    Attributes:
        count: Colors given.
        required: Colors needed (2).
    """

    count: int
    required: int


@dataclass(frozen=True)
class IdenticalColors:
    """Every jersey color was the same, so there are not two teams to split."""


type TeamCentroidsResult = TeamCentroids | TooFewPlayers | IdenticalColors


@dataclass(frozen=True)
class AssignedTeam:
    """A player assigned to a team.

    Attributes:
        team: 0 (darker centroid) or 1.
        distance: Distance to that team's centroid, Lab units.
    """

    team: Team
    distance: float


@dataclass(frozen=True)
class NoTeamMatch:
    """The color is too far from both teams (a referee, or an occluded player).

    Attributes:
        nearest_distance: Distance to the closer centroid, Lab units.
        max_distance: The cutoff that was exceeded, Lab units.
    """

    nearest_distance: float
    max_distance: float


type TeamAssignmentResult = AssignedTeam | NoTeamMatch


def to_lab(image: ImageArray) -> FloatArray:
    """Convert a BGR uint8 image to OpenCV 8-bit Lab, as floats.

    Args:
        image: BGR image, shape (H, W, 3), uint8. H or W may be 0.

    Returns:
        Lab image, shape (H, W, 3), float64, channels 0-255.

    Raises:
        ValueError: Programming error: the image is not uint8 with 3 channels.
    """
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != LAB_CHANNELS:
        raise ValueError(f"expected a BGR uint8 image of shape (H, W, 3), got {image.dtype} {image.shape}")
    if image.size == 0:
        return np.zeros(image.shape, dtype=np.float64)
    return cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float64)


def estimate_floor_color(frame: ImageArray, player_boxes: list[tuple[int, int, int, int]]) -> FloorColorResult:
    """Estimate the court floor color as the median Lab color outside player boxes.

    Most of a broadcast frame is floor, so the median of non-player pixels
    is a stable floor estimate.

    Args:
        frame: Full BGR frame, shape (H, W, 3), uint8.
        player_boxes: Player boxes as (x1, y1, x2, y2) pixel ints; may be empty.

    Returns:
        FloorColor with the median color.
        NoFloorPixels if the boxes cover every pixel (or the frame is empty).

    Raises:
        ValueError: Programming error: the frame is not BGR uint8.
    """
    lab = to_lab(frame)
    outside = np.ones(lab.shape[:2], dtype=np.bool_)
    for x1, y1, x2, y2 in player_boxes:
        outside[max(y1, 0) : max(y2, 0), max(x1, 0) : max(x2, 0)] = False
    if not outside.any():
        return NoFloorPixels()
    return FloorColor(lab=np.asarray(np.median(lab[outside], axis=0), dtype=np.float64))


def floor_mask(crop_lab: FloatArray, floor_color: FloatArray, tolerance: float) -> BoolArray:
    """Mark the pixels of a crop that match the floor color.

    Args:
        crop_lab: Lab crop, shape (H, W, 3).
        floor_color: Floor color, shape (3,), Lab units.
        tolerance: Maximum distance from the floor color to count as floor, Lab units.
            A negative tolerance matches nothing.

    Returns:
        Boolean mask, shape (H, W), True where the pixel is floor.
    """
    return np.asarray(np.linalg.norm(crop_lab - floor_color, axis=2) <= tolerance, dtype=np.bool_)


def torso_region(crop: ImageArray) -> ImageArray:
    """Return the torso part of a player crop, where the jersey is.

    Args:
        crop: Player crop, shape (H, W, 3).

    Returns:
        The crop's rows 20%-55% and middle 50% of columns. Empty if the crop is too small.
    """
    height, width = crop.shape[:2]
    top, bottom = int(height * TORSO_TOP_FRACTION), int(height * TORSO_BOTTOM_FRACTION)
    left, right = int(width * TORSO_SIDE_FRACTION), int(width * (1 - TORSO_SIDE_FRACTION))
    return crop[top:bottom, left:right]


def jersey_color(crop: ImageArray, floor_color: FloatArray, floor_tolerance: float) -> JerseyColorResult:
    """Return a player's jersey color: the median Lab color of the torso, floor pixels removed.

    Args:
        crop: Player crop, BGR uint8, shape (H, W, 3).
        floor_color: Floor color, shape (3,), Lab units.
        floor_tolerance: Distance within which a pixel counts as floor, Lab units.

    Returns:
        JerseyColor with the median torso color.
        CropTooSmall if the torso region has no pixels.
        TorsoAllFloor if every torso pixel matches the floor.

    Raises:
        ValueError: Programming error: the crop is not BGR uint8.
    """
    torso = torso_region(crop)
    if torso.size == 0:
        return CropTooSmall(height_px=crop.shape[0], width_px=crop.shape[1])
    lab = to_lab(torso)
    jersey_pixels = lab[~floor_mask(lab, floor_color, floor_tolerance)]
    if jersey_pixels.shape[0] == 0:
        return TorsoAllFloor()
    return JerseyColor(lab=np.asarray(np.median(jersey_pixels, axis=0), dtype=np.float64))


def fit_team_centroids(colors: FloatArray, seed: int) -> TeamCentroidsResult:
    """Fit two team colors with k-means, ordered darker team first.

    Call once on frame 1 and keep the result: ordering by lightness (L)
    makes team 0 / team 1 reproducible for a given clip.

    Args:
        colors: Jersey colors, shape (N, 3), Lab units.
        seed: Random seed for k-means.

    Returns:
        TeamCentroids, shape (2, 3), sorted by L ascending.
        TooFewPlayers if fewer than 2 colors are given.
        IdenticalColors if every color is the same.

    Raises:
        ValueError: Programming error: colors is not shaped (N, 3).
    """
    if colors.ndim != 2 or colors.shape[1] != LAB_CHANNELS:
        raise ValueError(f"colors must have shape (N, 3), got {colors.shape}")
    if colors.shape[0] < TEAM_COUNT:
        return TooFewPlayers(count=colors.shape[0], required=TEAM_COUNT)
    if np.unique(colors, axis=0).shape[0] < TEAM_COUNT:
        return IdenticalColors()
    model = KMeans(n_clusters=TEAM_COUNT, random_state=seed, n_init=KMEANS_RESTARTS).fit(colors)
    centroids = np.asarray(model.cluster_centers_, dtype=np.float64)
    return TeamCentroids(centroids=centroids[np.argsort(centroids[:, 0])])


def assign_team(color: FloatArray, centroids: TeamCentroids, max_distance: float) -> TeamAssignmentResult:
    """Assign a jersey color to the nearest locked team centroid (L2 distance).

    Args:
        color: Jersey color, shape (3,), Lab units.
        centroids: Locked centroids from ``fit_team_centroids``.
        max_distance: Colors farther than this from both centroids get no team, Lab units.

    Returns:
        AssignedTeam with the team and its distance.
        NoTeamMatch if both centroids are farther than max_distance.
    """
    distances = np.linalg.norm(centroids.centroids - color, axis=1)
    nearest_distance = float(distances.min())
    if nearest_distance > max_distance:
        return NoTeamMatch(nearest_distance=nearest_distance, max_distance=max_distance)
    team: Team = 0 if distances[0] <= distances[1] else 1
    return AssignedTeam(team=team, distance=nearest_distance)

"""Keep the pixel-to-court homography correct while the broadcast camera moves.

The first homography comes from landmarks clicked on frame 1. After that, each
frame is matched to the last *keyframe* (the last frame whose homography was
accepted) with ORB features and a RANSAC homography, players masked out so
only the floor, lines and stands are used. The new court homography is the
keyframe's homography chained with that camera motion.

If matching fails, or the result would make the court jump implausibly far,
the last good homography is held and the keyframe stays the same, so the next
frame is matched against a frame whose homography is known to be good.

Images are grayscale uint8. Masks are uint8 with 255 where features may be
used and 0 where they may not.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from court_map.court import COURT_LENGTH_FT, COURT_WIDTH_FT
from court_map.geometry import CourtPoints, FloatArray, pixel_to_court

GrayImage = NDArray[np.uint8]
Mask = NDArray[np.uint8]

MASK_ALLOWED: int = 255
MIN_HOMOGRAPHY_MATCHES: int = 4


@dataclass(frozen=True)
class TrackingSettings:
    """Tuning values for frame-to-keyframe matching.

    Attributes:
        orb_features: Maximum ORB keypoints per image.
        ratio_test: Lowe ratio; a match is kept when best < ratio * second best distance.
        min_matches: Fewest ratio-test matches to attempt a fit.
        min_inliers: Fewest RANSAC inliers to accept a fit.
        ransac_threshold_px: Maximum reprojection error for a RANSAC inlier, pixels.
        max_jump_ft_per_frame: Largest allowed shift of any reference point per
            frame elapsed since the keyframe, feet. Broadcast pans move the view
            well under 1 ft per frame at 30 fps.
        player_padding_px: Extra margin masked out around each player box, pixels.
        floor_margin_ft: Floor area kept around the court for features, feet.
    """

    orb_features: int = 2000
    ratio_test: float = 0.75
    min_matches: int = 20
    min_inliers: int = 15
    ransac_threshold_px: float = 3.0
    max_jump_ft_per_frame: float = 2.0
    player_padding_px: int = 10
    floor_margin_ft: float = 3.0


@dataclass(frozen=True)
class FrameMotion:
    """The camera motion from the current frame to the keyframe.

    Attributes:
        matrix: 3x3 homography mapping current-frame pixels to keyframe pixels.
        inlier_count: RANSAC inliers supporting it.
    """

    matrix: FloatArray
    inlier_count: int


@dataclass(frozen=True)
class TooFewFeatures:
    """One image had too few ORB keypoints to match.

    Attributes:
        found: Keypoints in the image with fewer.
        required: Keypoints needed.
    """

    found: int
    required: int


@dataclass(frozen=True)
class TooFewMatches:
    """Too few keypoint matches survived the ratio test.

    Attributes:
        count: Matches kept.
        required: Matches needed.
    """

    count: int
    required: int


@dataclass(frozen=True)
class TooFewInliers:
    """RANSAC found a homography, but too few matches agree with it.

    Attributes:
        count: Inliers found.
        required: Inliers needed.
    """

    count: int
    required: int


@dataclass(frozen=True)
class MotionFitFailed:
    """OpenCV returned no homography from the matches."""


type MotionFailure = TooFewFeatures | TooFewMatches | TooFewInliers | MotionFitFailed
type MotionResult = FrameMotion | MotionFailure


@dataclass(frozen=True)
class ImplausibleJump:
    """The new homography moves a reference point too far from where the last one put it.

    Attributes:
        shift_ft: Largest reference-point shift, feet (inf if a point reached the horizon).
        max_jump_ft: The allowed maximum for the frames elapsed, feet.
    """

    shift_ft: float
    max_jump_ft: float


@dataclass(frozen=True)
class KeyFrame:
    """The last frame whose homography was accepted.

    Attributes:
        frame_index: 0-based frame number.
        gray: The frame, grayscale.
        mask: Where features may be used in it.
        homography: Its pixel-to-court homography.
    """

    frame_index: int
    gray: GrayImage
    mask: Mask
    homography: FloatArray


@dataclass(frozen=True)
class Updated:
    """The frame got a new homography and became the keyframe.

    Attributes:
        homography: The new pixel-to-court homography.
        inlier_count: RANSAC inliers supporting the camera motion.
    """

    homography: FloatArray
    inlier_count: int


@dataclass(frozen=True)
class Held:
    """The frame reused the last good homography.

    Attributes:
        homography: The held pixel-to-court homography.
        reason: Why the new one was rejected.
    """

    homography: FloatArray
    reason: MotionFailure | ImplausibleJump


type TrackingStep = Updated | Held


def feature_mask(
    shape: tuple[int, int], player_boxes: list[tuple[float, float, float, float]], padding_px: int
) -> Mask:
    """Build a mask that allows features everywhere except on and around players.

    Players move independently of the camera, so their features would corrupt
    the camera-motion estimate.

    Args:
        shape: (height, width) of the frame, pixels.
        player_boxes: (x1, y1, x2, y2) boxes, pixels; may be empty or reach past the frame.
        padding_px: Margin added around each box, pixels.

    Returns:
        Mask of the given shape: 255 where features are allowed, 0 on players.
    """
    mask = np.full(shape, MASK_ALLOWED, dtype=np.uint8)
    height, width = shape
    for x1, y1, x2, y2 in player_boxes:
        left, top = max(int(x1) - padding_px, 0), max(int(y1) - padding_px, 0)
        right, bottom = min(int(x2) + padding_px, width), min(int(y2) + padding_px, height)
        mask[top:bottom, left:right] = 0
    return mask


def floor_mask(shape: tuple[int, int], pixel_to_court: FloatArray, margin_ft: float) -> Mask:
    """Build a mask that allows features only on the court floor.

    The homography models the floor plane only. Crowd, benches and stands are
    off that plane (and the crowd moves), so their features bias the camera
    motion estimate.

    Args:
        shape: (height, width) of the frame, pixels.
        pixel_to_court: Homography of this frame (or the nearest known one).
        margin_ft: Floor kept outside the court lines, feet.

    Returns:
        Mask of the given shape: 255 inside the projected court, 0 elsewhere.
        All 255 if a court corner lies behind the camera, since the floor
        outline cannot be drawn then.
    """
    corners_ft = np.array(
        [
            [-margin_ft, -margin_ft],
            [COURT_LENGTH_FT + margin_ft, -margin_ft],
            [COURT_LENGTH_FT + margin_ft, COURT_WIDTH_FT + margin_ft],
            [-margin_ft, COURT_WIDTH_FT + margin_ft],
        ]
    )
    homogeneous = np.hstack([corners_ft, np.ones((4, 1))]) @ np.linalg.inv(pixel_to_court).T
    if np.any(homogeneous[:, 2] <= 0):
        return np.full(shape, MASK_ALLOWED, dtype=np.uint8)
    corners_px = np.round(homogeneous[:, :2] / homogeneous[:, 2:3]).astype(np.int32)
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [corners_px], MASK_ALLOWED)
    return mask


def estimate_motion(
    current: GrayImage, current_mask: Mask, keyframe: GrayImage, keyframe_mask: Mask, settings: TrackingSettings
) -> MotionResult:
    """Estimate the homography mapping current-frame pixels to keyframe pixels.

    Args:
        current: Current frame, grayscale.
        current_mask: Allowed feature area in the current frame.
        keyframe: Keyframe, grayscale.
        keyframe_mask: Allowed feature area in the keyframe.
        settings: Matching thresholds.

    Returns:
        FrameMotion with the matrix and its inlier count.
        TooFewFeatures if either image has fewer than ``min_matches`` keypoints.
        TooFewMatches if fewer than ``min_matches`` matches pass the ratio test.
        MotionFitFailed if RANSAC returns no homography.
        TooFewInliers if fewer than ``min_inliers`` matches agree with the fit.
    """
    orb = cv2.ORB.create(nfeatures=settings.orb_features)
    current_points, current_descriptors = orb.detectAndCompute(current, current_mask)
    keyframe_points, keyframe_descriptors = orb.detectAndCompute(keyframe, keyframe_mask)
    fewest = min(len(current_points), len(keyframe_points))
    if fewest < settings.min_matches or current_descriptors is None or keyframe_descriptors is None:
        return TooFewFeatures(found=fewest, required=settings.min_matches)
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(current_descriptors, keyframe_descriptors, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < settings.ratio_test * p[1].distance]
    if len(good) < max(settings.min_matches, MIN_HOMOGRAPHY_MATCHES):
        return TooFewMatches(count=len(good), required=max(settings.min_matches, MIN_HOMOGRAPHY_MATCHES))
    source = np.array([current_points[m.queryIdx].pt for m in good], dtype=np.float32)
    destination = np.array([keyframe_points[m.trainIdx].pt for m in good], dtype=np.float32)
    matrix, inliers = cv2.findHomography(source, destination, cv2.RANSAC, settings.ransac_threshold_px)
    if matrix is None:
        return MotionFitFailed()
    inlier_count = int(inliers.sum())
    if inlier_count < settings.min_inliers:
        return TooFewInliers(count=inlier_count, required=settings.min_inliers)
    return FrameMotion(matrix=np.asarray(matrix, dtype=np.float64), inlier_count=inlier_count)


def chain_homography(keyframe_to_court: FloatArray, current_to_keyframe: FloatArray) -> FloatArray:
    """Compose camera motion with the keyframe's court homography.

    Args:
        keyframe_to_court: 3x3, keyframe pixels to court feet.
        current_to_keyframe: 3x3, current pixels to keyframe pixels.

    Returns:
        3x3 homography mapping current-frame pixels to court feet.
    """
    return np.asarray(keyframe_to_court @ current_to_keyframe, dtype=np.float64)


def largest_shift_ft(old: FloatArray, new: FloatArray, reference_pixels: FloatArray) -> float:
    """Return how far the farthest reference point moves on court between two homographies.

    Args:
        old: Previous pixel-to-court homography.
        new: Candidate pixel-to-court homography.
        reference_pixels: Fixed image points to compare, shape (N, 2), pixels.
            Use points on the floor, not in the stands near the horizon.

    Returns:
        Largest shift, feet; 0 for no points; inf if either homography puts a point on the horizon.
    """
    match pixel_to_court(old, reference_pixels), pixel_to_court(new, reference_pixels):
        case CourtPoints(points=old_points), CourtPoints(points=new_points):
            return float(np.linalg.norm(new_points - old_points, axis=1).max(initial=0.0))
        case _:
            return float("inf")


def step(
    keyframe: KeyFrame,
    frame_index: int,
    current: GrayImage,
    current_mask: Mask,
    reference_pixels: FloatArray,
    settings: TrackingSettings,
) -> tuple[KeyFrame, TrackingStep]:
    """Advance tracking by one frame: update the homography or hold the last good one.

    Args:
        keyframe: The last accepted frame and its homography.
        frame_index: 0-based number of the current frame, greater than the keyframe's.
        current: Current frame, grayscale.
        current_mask: Allowed feature area in the current frame.
        reference_pixels: Floor points used for the jump check, shape (N, 2), pixels.
        settings: Matching and jump thresholds.

    Returns:
        The keyframe for the next call (the current frame if updated, else unchanged)
        and the step taken: Updated, or Held with the reason.
    """
    # shortcut: chaining keyframes accumulates small drift over long clips; re-anchor on landmarks if clips exceed ~30 s.
    motion = estimate_motion(current, current_mask, keyframe.gray, keyframe.mask, settings)
    if not isinstance(motion, FrameMotion):
        return keyframe, Held(homography=keyframe.homography, reason=motion)
    candidate = chain_homography(keyframe.homography, motion.matrix)
    shift_ft = largest_shift_ft(keyframe.homography, candidate, reference_pixels)
    max_jump_ft = settings.max_jump_ft_per_frame * max(frame_index - keyframe.frame_index, 1)
    if shift_ft > max_jump_ft:
        return keyframe, Held(keyframe.homography, ImplausibleJump(shift_ft=shift_ft, max_jump_ft=max_jump_ft))
    updated = Updated(homography=candidate, inlier_count=motion.inlier_count)
    return KeyFrame(frame_index, current, current_mask, candidate), updated

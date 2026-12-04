"""Tests for court_map.tracking, using a seeded synthetic texture warped by known motions."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from court_map.tracking import (
    FrameMotion,
    GrayImage,
    Held,
    ImplausibleJump,
    KeyFrame,
    Mask,
    TooFewFeatures,
    TooFewInliers,
    TooFewMatches,
    TrackingSettings,
    Updated,
    chain_homography,
    estimate_motion,
    feature_mask,
    floor_mask,
    largest_shift_ft,
    step,
)

HEIGHT, WIDTH = 360, 640
SETTINGS = TrackingSettings()
SHIFT_X_PX, SHIFT_Y_PX = 5.0, 3.0
REFERENCE_PIXELS = np.array([[100.0, 300.0], [320.0, 300.0], [540.0, 300.0]])
ONE_FOOT_PER_PIXEL = np.eye(3)


def _texture(seed: int) -> GrayImage:
    noise = np.random.default_rng(seed).integers(0, 256, (HEIGHT, WIDTH), dtype=np.uint8)
    return np.asarray(cv2.GaussianBlur(noise, (5, 5), 1.0), dtype=np.uint8)


def _translation(dx: float, dy: float) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])


def _shifted(image: GrayImage, dx: float, dy: float) -> GrayImage:
    """The image as seen after the camera content moves by (dx, dy) pixels."""
    return np.asarray(cv2.warpPerspective(image, _translation(dx, dy), (WIDTH, HEIGHT)), dtype=np.uint8)


def _open_mask() -> Mask:
    return feature_mask((HEIGHT, WIDTH), [], 0)


KEY_IMAGE = _texture(seed=0)
CURRENT_IMAGE = _shifted(KEY_IMAGE, SHIFT_X_PX, SHIFT_Y_PX)


def _keyframe(homography: np.ndarray = ONE_FOOT_PER_PIXEL, frame_index: int = 0) -> KeyFrame:
    return KeyFrame(frame_index=frame_index, gray=KEY_IMAGE, mask=_open_mask(), homography=homography)


def test_feature_mask_blocks_padded_box() -> None:
    mask = feature_mask((100, 100), [(20.0, 30.0, 40.0, 60.0)], padding_px=5)
    assert (mask[25:65, 15:45] == 0).all()
    assert mask[24, 30] == 255 and mask[30, 46] == 255


def test_feature_mask_no_boxes_allows_everything() -> None:
    assert (feature_mask((10, 10), [], padding_px=5) == 255).all()


def test_feature_mask_clips_boxes_past_the_frame() -> None:
    mask = feature_mask((50, 50), [(-20.0, -20.0, 10.0, 10.0), (45.0, 45.0, 90.0, 90.0)], padding_px=0)
    assert (mask[:10, :10] == 0).all() and (mask[45:, 45:] == 0).all()
    assert mask[25, 25] == 255


def test_floor_mask_covers_court_only() -> None:
    mask = floor_mask((60, 100), np.eye(3), margin_ft=0.0)  # 1 px per foot: court spans 94 x 50 px
    assert mask[25, 47] == 255 and mask[49, 93] == 255
    assert mask[55, 47] == 0 and mask[25, 97] == 0


def test_floor_mask_margin_grows_area() -> None:
    assert floor_mask((60, 100), np.eye(3), margin_ft=3.0)[52, 47] == 255


def test_floor_mask_corner_behind_camera_allows_everything() -> None:
    court_to_pixel = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, -0.05, 1.0]])  # court y > 20 ft is behind the camera
    mask = floor_mask((60, 100), np.linalg.inv(court_to_pixel), margin_ft=0.0)
    assert (mask == 255).all()


def test_estimate_motion_recovers_known_translation() -> None:
    result = estimate_motion(CURRENT_IMAGE, _open_mask(), KEY_IMAGE, _open_mask(), SETTINGS)
    assert isinstance(result, FrameMotion)
    # Current -> keyframe undoes the shift.
    assert result.matrix @ [320.0, 180.0, 1.0] == pytest.approx([320.0 - SHIFT_X_PX, 180.0 - SHIFT_Y_PX, 1.0], abs=0.3)
    assert result.inlier_count >= SETTINGS.min_inliers


def test_estimate_motion_identical_frames_is_identity() -> None:
    result = estimate_motion(KEY_IMAGE, _open_mask(), KEY_IMAGE, _open_mask(), SETTINGS)
    assert isinstance(result, FrameMotion)
    assert result.matrix == pytest.approx(np.eye(3), abs=1e-3)


def test_estimate_motion_blank_frame_has_no_features() -> None:
    blank = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    assert estimate_motion(blank, _open_mask(), KEY_IMAGE, _open_mask(), SETTINGS) == TooFewFeatures(0, 20)


def test_estimate_motion_fully_masked_frame_has_no_features() -> None:
    closed = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    assert estimate_motion(CURRENT_IMAGE, closed, KEY_IMAGE, _open_mask(), SETTINGS) == TooFewFeatures(0, 20)


def test_estimate_motion_unrelated_frames_have_too_few_matches() -> None:
    result = estimate_motion(_texture(seed=1), _open_mask(), KEY_IMAGE, _open_mask(), SETTINGS)
    assert isinstance(result, TooFewMatches)


def test_estimate_motion_too_few_inliers() -> None:
    strict = TrackingSettings(min_inliers=1_000_000)
    result = estimate_motion(CURRENT_IMAGE, _open_mask(), KEY_IMAGE, _open_mask(), strict)
    assert isinstance(result, TooFewInliers) and result.required == 1_000_000


def test_chain_homography_composes_in_order() -> None:
    to_court = np.diag([0.1, 0.1, 1.0])
    motion = _translation(-SHIFT_X_PX, -SHIFT_Y_PX)
    chained = chain_homography(to_court, motion)
    assert chained @ [10.0, 20.0, 1.0] == pytest.approx([0.5, 1.7, 1.0])


def test_chain_homography_identity_motion() -> None:
    to_court = np.diag([0.1, 0.2, 1.0])
    assert chain_homography(to_court, np.eye(3)) == pytest.approx(to_court)


def test_largest_shift_known_translation() -> None:
    assert largest_shift_ft(np.eye(3), _translation(3.0, 4.0), REFERENCE_PIXELS) == pytest.approx(5.0)


def test_largest_shift_same_homography_is_zero() -> None:
    assert largest_shift_ft(np.eye(3), np.eye(3), REFERENCE_PIXELS) == 0.0


def test_largest_shift_no_points_is_zero() -> None:
    assert largest_shift_ft(np.eye(3), _translation(3.0, 4.0), np.zeros((0, 2))) == 0.0


def test_largest_shift_horizon_point_is_infinite() -> None:
    horizon = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, -1 / 300, 1.0]])  # y = 300 maps to infinity
    assert largest_shift_ft(np.eye(3), horizon, REFERENCE_PIXELS) == float("inf")


def test_step_updates_and_advances_keyframe() -> None:
    scale = np.diag([0.1, 0.1, 1.0])  # 0.5 ft shift: well under the limit
    keyframe, result = step(_keyframe(scale), 1, CURRENT_IMAGE, _open_mask(), REFERENCE_PIXELS, SETTINGS)
    assert isinstance(result, Updated)
    assert keyframe.frame_index == 1 and keyframe.gray is CURRENT_IMAGE
    assert result.homography @ [320.0, 180.0, 1.0] == pytest.approx([31.5, 17.7, 1.0], abs=0.03)


def test_step_holds_on_motion_failure_and_keeps_keyframe() -> None:
    start = _keyframe()
    blank = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    keyframe, result = step(start, 1, blank, _open_mask(), REFERENCE_PIXELS, SETTINGS)
    assert keyframe is start
    assert isinstance(result, Held) and result.reason == TooFewFeatures(0, 20)
    assert result.homography is start.homography


def test_step_holds_on_implausible_jump() -> None:
    # 1 ft per pixel: a 5.8 px move is a 5.8 ft jump, over the 2 ft limit for one frame.
    start = _keyframe(ONE_FOOT_PER_PIXEL)
    keyframe, result = step(start, 1, CURRENT_IMAGE, _open_mask(), REFERENCE_PIXELS, SETTINGS)
    assert keyframe is start
    assert isinstance(result, Held) and isinstance(result.reason, ImplausibleJump)
    assert result.reason.shift_ft == pytest.approx(np.hypot(SHIFT_X_PX, SHIFT_Y_PX), abs=0.3)
    assert result.reason.max_jump_ft == 2.0


def test_step_allows_larger_jump_after_held_frames() -> None:
    # Same 5.8 ft move, but 3 frames since the keyframe allows 6 ft.
    _, result = step(
        _keyframe(ONE_FOOT_PER_PIXEL, frame_index=0), 3, CURRENT_IMAGE, _open_mask(), REFERENCE_PIXELS, SETTINGS
    )
    assert isinstance(result, Updated)

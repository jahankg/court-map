"""Tests for court_map.ball_path, using hand-built tracks, holds and events."""

from __future__ import annotations

import pytest

from court_map.ball_path import (
    BallPathSettings,
    DetectedOnly,
    HeldBy,
    InFlight,
    NoBall,
    TrackedFrame,
    build_history,
    drop_ball_jumps,
    infer_ball_path,
    interpolate,
    release_frame,
    track_position,
)
from court_map.passes import CourtPoint, Hold, Pass, Shot

SETTINGS = BallPathSettings()
PASSER, RECEIVER = (10.0, 10.0), (30.0, 10.0)


def _frames(count: int, detected: dict[int, CourtPoint] | None = None) -> list[TrackedFrame]:
    """Track 0 stands at PASSER and track 1 at RECEIVER on every frame."""
    detected = detected or {}
    return [TrackedFrame(i, {0: PASSER, 1: RECEIVER}, detected.get(i)) for i in range(count)]


def _hold(track: int, first: int, last: int, at: CourtPoint) -> Hold:
    return Hold(track, 0, first, last, at, at, last - first + 1)


def test_track_position_before_between_and_after() -> None:
    history = build_history([TrackedFrame(2, {5: (1.0, 1.0)}, None), TrackedFrame(6, {5: (3.0, 3.0)}, None)])
    assert track_position(history, 5, 0) == (1.0, 1.0)  # before first sighting: first position
    assert track_position(history, 5, 4) == (1.0, 1.0)  # between: latest earlier position
    assert track_position(history, 5, 9) == (3.0, 3.0)


def test_build_history_empty() -> None:
    assert build_history([]) == {}


def test_interpolate_ends_and_middle() -> None:
    assert interpolate((0.0, 0.0), (10.0, 20.0), 0.0) == (0.0, 0.0)
    assert interpolate((0.0, 0.0), (10.0, 20.0), 0.5) == pytest.approx((5.0, 10.0))
    assert interpolate((0.0, 0.0), (10.0, 20.0), 1.0) == pytest.approx((10.0, 20.0))


def test_release_frame_leaves_in_time_and_clamps() -> None:
    assert release_frame(0, 40, PASSER, RECEIVER, 1.2) == 23  # 20 ft / 1.2 = 16.7 -> 17 frames
    assert release_frame(30, 40, PASSER, RECEIVER, 1.2) == 30  # never before the hold ends
    assert release_frame(0, 40, PASSER, PASSER, 1.2) == 40  # zero distance: leaves on arrival


def test_infer_ball_path_holds_and_pass_flight() -> None:
    holds = [_hold(0, 0, 2, PASSER), _hold(1, 40, 42, RECEIVER)]
    path = infer_ball_path(_frames(43), holds, [Pass(2, 40, 0, PASSER, RECEIVER)], SETTINGS)
    assert path[1] == HeldBy(0, PASSER) and path[23] == HeldBy(0, PASSER)
    assert isinstance(path[31], InFlight) and path[31].position_ft == pytest.approx((20.0, 10.0), abs=1.3)
    assert path[41] == HeldBy(1, RECEIVER)


def test_infer_ball_path_same_holder_keeps_ball() -> None:
    holds = [_hold(0, 0, 2, PASSER), _hold(0, 30, 32, PASSER)]
    assert all(point == HeldBy(0, PASSER) for point in infer_ball_path(_frames(33), holds, [], SETTINGS))


def test_infer_ball_path_shot_goes_to_basket_then_rebounder() -> None:
    basket = (5.25, 25.0)
    holds = [_hold(0, 0, 2, PASSER), _hold(1, 60, 62, RECEIVER)]
    shot = Shot(2, 30, 0, PASSER, basket)
    path = infer_ball_path(_frames(63), holds, [shot], SETTINGS)
    assert path[30] == InFlight(basket)  # at the hoop
    assert isinstance(path[45], InFlight) and path[45].position_ft == pytest.approx(interpolate(basket, RECEIVER, 0.5))
    assert path[60] == HeldBy(1, RECEIVER)


def test_infer_ball_path_shot_with_no_rebounder_ends_at_basket() -> None:
    path = infer_ball_path(_frames(40), [_hold(0, 0, 2, PASSER)], [Shot(2, 30, 0, PASSER, (5.25, 25.0))], SETTINGS)
    assert path[30] == InFlight((5.25, 25.0)) and path[35] == NoBall()


def test_infer_ball_path_unlinked_frames_use_detection() -> None:
    holds = [_hold(0, 0, 2, PASSER), _hold(1, 100, 102, RECEIVER)]  # 98-frame gap > max_link_frames
    path = infer_ball_path(_frames(103, {50: (40.0, 40.0)}), holds, [], SETTINGS)
    assert path[50] == DetectedOnly((40.0, 40.0)) and path[51] == NoBall()


def test_infer_ball_path_no_holds() -> None:
    path = infer_ball_path(_frames(2, {1: (5.0, 5.0)}), [], [], SETTINGS)
    assert path == [NoBall(), DetectedOnly((5.0, 5.0))]
    assert infer_ball_path([], [], [], SETTINGS) == []


def test_drop_ball_jumps_removes_false_ball_far_from_play() -> None:
    seen = [(0, (90.0, 33.0)), (2, (68.0, 40.0)), (3, (68.0, 40.0)), (14, (86.0, 24.0))]
    assert drop_ball_jumps(seen, SETTINGS) == {0, 14}  # 23 ft in 2 frames is impossible; 14 ft in 14 frames is fine


def test_drop_ball_jumps_boundary_and_empty() -> None:
    assert drop_ball_jumps([(0, (0.0, 0.0)), (1, (5.5, 0.0))], SETTINGS) == {0, 1}  # exactly 2.5 + 3 ft
    assert drop_ball_jumps([(0, (0.0, 0.0)), (1, (5.6, 0.0))], SETTINGS) == {0}
    assert drop_ball_jumps([], SETTINGS) == set()


def test_infer_ball_path_before_first_hold_the_first_holder_has_it() -> None:
    path = infer_ball_path(_frames(30), [_hold(0, 10, 12, PASSER)], [], SETTINGS)
    assert path[0] == HeldBy(0, PASSER) and path[9] == HeldBy(0, PASSER)


def test_infer_ball_path_no_backfill_too_early_or_before_the_holder_is_seen() -> None:
    far = [_hold(0, 120, 122, PASSER)]
    assert infer_ball_path(_frames(123), far, [], SETTINGS)[0] == NoBall()  # 120 frames > max_link_frames
    late = [TrackedFrame(i, {0: PASSER} if i >= 5 else {1: RECEIVER}, None) for i in range(15)]
    path = infer_ball_path(late, [_hold(0, 10, 12, PASSER)], [], SETTINGS)
    assert path[2] == NoBall() and path[5] == HeldBy(0, PASSER)

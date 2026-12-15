"""Tests for court_map.pipeline: helpers, plus an end-to-end run on a synthetic clip."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from court_map.annotate import LandmarkSet
from court_map.ball_path import DetectedOnly, HeldBy, InFlight, NoBall
from court_map.detect import COCO_PERSON_CLASS, COCO_SPORTS_BALL_CLASS, REFEREE_CLASS, Detection, ImageArray
from court_map.geometry import CollinearPoints, PointsOnHorizon
from court_map.hidden import HiddenSettings
from court_map.io import EventRow, VideoNotFound, write_video
from court_map.passes import BallNotDetected, CourtPlayer, FramePossession, NoPlayerNearBall, Owner, Pass, Shot
from court_map.pipeline import (
    BallOffCourt,
    BallSeen,
    FrameState,
    LandmarkFrameMissing,
    NoPlayersOnFirstFrame,
    PipelineDone,
    PipelineSettings,
    ball_floor_pixel,
    ball_near_hoop,
    ball_trail,
    court_players,
    crop,
    drop_extra_players,
    event_row,
    holder,
    locate_ball,
    owner_flags,
    player_trails,
    players_on_court,
    position_rows,
    postprocess,
    project_point,
    reference_pixels,
    run,
    visible_passes,
)
from court_map.player_tracks import TrackSettings
from court_map.teams import JerseyColor, JerseyColorResult, TeamCentroids, TorsoAllFloor

PX_PER_FT = 10.0
BALL_BOX = (0.0, 0.0, 1.0, 1.0)  # placeholder pixel box for hand-built states
SCALE_H = np.diag([1 / PX_PER_FT, 1 / PX_PER_FT, 1.0])  # pixel -> feet at 10 px per foot


def _player(box: tuple[float, float, float, float], confidence: float = 0.9) -> Detection:
    return Detection(0, box, "player", confidence)


def _state(frame: int, ball: BallSeen | BallNotDetected, players: tuple[CourtPlayer, ...] = ()) -> FrameState:
    """A frame whose drawn ball is its detection (no hold infers anything)."""
    path = DetectedOnly(ball.position_ft) if isinstance(ball, BallSeen) else NoBall()
    possession = FramePossession(frame, BallNotDetected())
    return FrameState(frame, players, tuple(BALL_BOX for _ in players), ball, possession, False, ball_path=path)


# --- helpers -----------------------------------------------------------------


def test_reference_pixels_lower_frame_grid() -> None:
    points = reference_pixels(1000, 100)
    assert points.shape == (9, 2)
    assert points[0].tolist() == [200.0, 60.0] and points[-1].tolist() == [800.0, 90.0]


def test_locate_ball_picks_most_confident_on_court() -> None:
    low, high = Detection(0, (10, 10, 12, 12), "ball", 0.3), Detection(0, (20, 20, 22, 22), "ball", 0.8)
    assert locate_ball(np.eye(3), [low, _player((0, 0, 9, 9)), high], [], 0.0) == BallSeen(
        (21.0, 22.0), (20, 20, 22, 22)
    )


def test_locate_ball_skips_off_court_candidate() -> None:
    fan = Detection(0, (200, 200, 202, 202), "ball", 0.9)
    real = Detection(0, (10, 10, 12, 12), "ball", 0.3)
    assert locate_ball(np.eye(3), [fan, real], [], 0.0) == BallSeen((11.0, 12.0), (10, 10, 12, 12))


def test_locate_ball_none_found() -> None:
    assert locate_ball(np.eye(3), [_player((0, 0, 9, 9))], [], 0.0) == BallNotDetected()
    assert locate_ball(np.eye(3), [], [], 0.0) == BallNotDetected()


def test_locate_ball_all_off_court() -> None:
    fans = [Detection(0, (200, 200, 202, 202), "ball", 0.9), Detection(0, (300, 0, 302, 2), "ball", 0.5)]
    assert locate_ball(np.eye(3), fans, [], 0.0) == BallOffCourt(2)


def test_locate_ball_on_horizon() -> None:
    horizon = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0.01, 1.0]])
    assert locate_ball(horizon, [Detection(0, (-1, -102, 1, -100), "ball", 0.9)], [], 0.0) == BallOffCourt(1)


def test_ball_floor_pixel_held_ball_uses_holder_feet() -> None:
    assert ball_floor_pixel((110, 140, 120, 150), [(100, 100, 140, 200)]) == (115.0, 200)


def test_ball_floor_pixel_loose_ball_uses_own_bottom() -> None:
    assert ball_floor_pixel((300, 40, 310, 50), [(100, 100, 140, 200)]) == (305.0, 50)


def test_ball_floor_pixel_no_players() -> None:
    assert ball_floor_pixel((300, 40, 310, 50), []) == (305.0, 50)


def test_project_point_known_scale() -> None:
    assert project_point(SCALE_H, (120.0, 200.0)) == pytest.approx((12.0, 20.0))


def test_project_point_horizon() -> None:
    horizon = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0.01, 1.0]])
    assert project_point(horizon, (0.0, -100.0)) == PointsOnHorizon((0,))


def test_players_on_court_drops_people_off_court() -> None:
    on, off = _player((100, 100, 140, 200)), _player((100, 600, 140, 700))  # feet at y = 70 ft
    kept = players_on_court(SCALE_H, [on, off], margin_ft=2.0)
    assert len(kept) == 1 and kept[0][0] == on
    assert kept[0][1] == pytest.approx((12.0, 20.0))


def test_players_on_court_margin_keeps_player_just_out() -> None:
    just_out = _player((100, 400, 140, 510))  # feet at y = 51 ft
    assert len(players_on_court(SCALE_H, [just_out], margin_ft=2.0)) == 1
    assert players_on_court(SCALE_H, [just_out], margin_ft=0.0) == []


def test_players_on_court_empty() -> None:
    assert players_on_court(SCALE_H, [], 2.0) == []


def test_crop_clips_to_frame() -> None:
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    assert crop(frame, (-10, -10, 50, 40)).shape == (40, 50, 3)
    assert crop(frame, (190, 90, 260, 160)).shape == (10, 10, 3)


def test_crop_outside_frame_is_empty() -> None:
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    assert crop(frame, (300, 300, 400, 400)).size == 0


def test_court_players_assigns_teams() -> None:
    centroids = TeamCentroids(np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]]))
    colors: list[JerseyColorResult] = [
        JerseyColor(np.array([5.0, 0, 0])),
        JerseyColor(np.array([95.0, 0, 0])),
        JerseyColor(np.array([50.0, 0, 0])),
        TorsoAllFloor(),
    ]
    players = court_players([(1.0, 1.0), (2.0, 2.0), (3.0, 3.0), (4.0, 4.0)], colors, centroids, 20.0)
    assert [p.team for p in players] == [0, 1, None, None]


def test_owner_flags_marks_owner() -> None:
    players = (CourtPlayer((1, 1), 0), CourtPlayer((2, 2), 1))
    owner = Owner(1, (2, 2), 1, 0.5)
    state = FrameState(
        0, players, (BALL_BOX,) * len(players), BallSeen((2, 2), BALL_BOX), FramePossession(0, owner), False
    )
    assert owner_flags(state) == [False, True]


def test_owner_flags_no_owner() -> None:
    state = FrameState(
        0,
        (CourtPlayer((1, 1), 0),),
        (BALL_BOX,),
        BallSeen((9, 9), BALL_BOX),
        FramePossession(0, NoPlayerNearBall(8.0, 4.0)),
        False,
    )
    assert owner_flags(state) == [False]


def test_position_rows_players_then_ball() -> None:
    state = _state(7, BallSeen((3.0, 4.0), BALL_BOX), (CourtPlayer((1.0, 2.0), 1),))
    rows = position_rows(state)
    assert [(r.label, r.x_ft, r.team) for r in rows] == [("player", 1.0, 1), ("ball", 3.0, None)]


def test_position_rows_no_ball() -> None:
    assert [r.label for r in position_rows(_state(0, BallNotDetected(), (CourtPlayer((1, 2), 0),)))] == ["player"]


def test_ball_trail_skips_missing_frames() -> None:
    states = [
        _state(0, BallSeen((0, 0), BALL_BOX)),
        _state(1, BallNotDetected()),
        _state(2, BallSeen((2, 0), BALL_BOX)),
    ]
    assert ball_trail(states, 2, trail_frames=30) == [(0, 0), (2, 0)]


def _tracked_state(frame: int, players: tuple[CourtPlayer, ...], ball: BallSeen | BallNotDetected) -> FrameState:
    return FrameState(
        frame, players, (BALL_BOX,) * len(players), ball, FramePossession(frame, BallNotDetected()), False
    )


def test_postprocess_fixes_flip_and_holder_team() -> None:
    states = [
        _tracked_state(i, (CourtPlayer((10.0, 10.0), 1 if i == 1 else 0),), BallSeen((10.5, 10.0), BALL_BOX))
        for i in range(3)
    ]
    processed, events = postprocess(states, TEST_SETTINGS)
    assert [s.players[0].team for s in processed] == [0, 0, 0] and events == []
    assert [s.track_ids for s in processed] == [(0,), (0,), (0,)]
    assert all(isinstance(s.ball_path, HeldBy) for s in processed)
    owner = processed[1].possession.owner
    assert isinstance(owner, Owner) and owner.team == 0


def test_postprocess_bridges_a_pass_without_detections() -> None:
    passer, receiver = CourtPlayer((10.0, 10.0), 0), CourtPlayer((30.0, 10.0), 0)
    states = [
        _tracked_state(
            i,
            (passer, receiver),
            BallSeen((10.5, 10.0), BALL_BOX)
            if i < 3
            else BallSeen((30.5, 10.0), BALL_BOX)
            if i >= 40
            else BallNotDetected(),
        )
        for i in range(43)
    ]
    processed, events = postprocess(states, TEST_SETTINGS)
    assert [type(e) for e in events] == [Pass]
    assert all(not isinstance(s.ball_path, NoBall) for s in processed)  # ball drawn on every frame
    # 20 ft at 1.2 ft/frame takes 17 frames, so the passer keeps the ball until frame 23.
    assert isinstance(processed[10].ball_path, HeldBy) and isinstance(processed[30].ball_path, InFlight)
    assert [r.label for r in position_rows(processed[30]) if r.label != "player"] == ["ball_in_flight"]


def test_postprocess_empty() -> None:
    assert postprocess([], TEST_SETTINGS) == ([], [])


def test_holder_found_and_missing() -> None:
    players = (CourtPlayer((1.0, 1.0), 0), CourtPlayer((5.0, 5.0), 1))
    assert holder(HeldBy(7, (5.0, 5.0)), players, (3, 7)) == Owner(1, (5.0, 5.0), 1, 0.0)
    assert holder(HeldBy(9, (5.0, 5.0)), players, (3, 7)) == BallNotDetected()
    assert holder(InFlight((2.0, 2.0)), players, (3, 7)) == BallNotDetected()


def test_ball_near_hoop() -> None:
    hoop = Detection(0, (100, 100, 120, 110), "hoop", 0.9)
    at_rim = Detection(0, (122, 100, 126, 104), "ball", 0.5)  # center (124, 102): inside the padded box
    far = Detection(0, (300, 300, 304, 304), "ball", 0.5)
    assert ball_near_hoop([hoop, at_rim], 0.5)
    assert not ball_near_hoop([hoop, far], 0.5)
    assert not ball_near_hoop([at_rim], 0.5)  # no hoop
    assert not ball_near_hoop([hoop, at_rim], 0.0)  # no padding: center is outside


def test_ball_trail_window_length() -> None:
    states = [_state(i, BallSeen((float(i), 0.0), BALL_BOX)) for i in range(10)]
    assert ball_trail(states, 9, trail_frames=3) == [(7.0, 0.0), (8.0, 0.0), (9.0, 0.0)]


def test_ball_trail_empty_when_ball_not_seen_now() -> None:
    states = [_state(0, BallSeen((0, 0), BALL_BOX)), _state(1, BallNotDetected())]
    assert ball_trail(states, 1, trail_frames=30) == []


def test_visible_passes_window() -> None:
    completed = Pass(0, 10, 0, (0, 0), (20, 0))
    assert visible_passes([completed], 9, 5) == []
    assert visible_passes([completed], 10, 5) == [completed]
    assert visible_passes([completed], 14, 5) == [completed]
    assert visible_passes([completed], 15, 5) == []


# --- end to end ----------------------------------------------------------------

WIDTH, HEIGHT, FRAME_COUNT, FPS = 640, 360, 25, 30.0
RED_BGR, BLUE_BGR = (0, 0, 220), (220, 60, 0)
PLAYER_BOXES = {
    "red_a": ((100, 100, 140, 200), RED_BGR),  # feet at (12, 20) ft
    "red_b": ((400, 100, 440, 200), RED_BGR),  # feet at (42, 20) ft
    "blue_a": ((250, 150, 290, 250), BLUE_BGR),  # feet at (27, 25) ft
    "blue_b": ((520, 200, 560, 300), BLUE_BGR),  # feet at (54, 30) ft
}
# Real landmark names whose court positions, at 10 px per foot, are these pixels.
LANDMARKS = LandmarkSet(
    frame_index=0,
    names=("left_baseline_near_corner", "left_free_throw_near", "left_lane_baseline_far", "left_free_throw_far"),
    pixels=((0.0, 0.0), (190.0, 170.0), (0.0, 330.0), (190.0, 330.0)),
)


def _ball_box(frame_index: int) -> tuple[float, float, float, float]:
    """Held by red_a for frames 0-5, passed along the floor for 6-20 (1.7 ft/frame), held by red_b from 21."""
    if frame_index < 6:
        return (115, 140, 125, 150)
    if frame_index < 21:
        x = 160 + (frame_index - 6) * 17
        return (x, 130, x + 10, 140)  # above blue_a (y 150-250), so nobody owns it in flight
    return (415, 140, 425, 150)


def _synthetic_clip(path: Path) -> None:
    noise = np.random.default_rng(0).integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    floor = np.asarray(cv2.GaussianBlur(noise, (5, 5), 1.0), dtype=np.uint8)
    for (x1, y1, x2, y2), color in PLAYER_BOXES.values():
        floor[y1:y2, x1:x2] = color
    assert write_video(path, [floor.copy() for _ in range(FRAME_COUNT)], FPS)


@dataclass
class ScriptedDetector:
    """Returns the scripted players and ball, one frame per call."""

    with_people: bool = True
    with_referee: bool = False
    calls: int = field(default=0)

    def predict_boxes(
        self, frame: ImageArray, *, image_size: int, min_confidence: float, classes: list[int], device: str
    ) -> NDArray[np.float32]:
        rows: list[tuple[float, ...]] = (
            [(*box, 0.9, COCO_PERSON_CLASS) for box, _ in PLAYER_BOXES.values()] if self.with_people else []
        )
        rows.append((*_ball_box(self.calls), 0.6, COCO_SPORTS_BALL_CLASS))
        if self.with_referee:
            rows.append((300, 50, 330, 120, 0.9, REFEREE_CLASS))  # feet at (31.5, 12) ft: on court
        self.calls += 1
        return np.array(rows, dtype=np.float32)


TEST_SETTINGS = PipelineSettings(image_sizes=(640,))


def test_run_end_to_end_finds_the_pass(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    _synthetic_clip(clip)
    result = run(clip, LANDMARKS, tmp_path / "out", ScriptedDetector(), "cpu", TEST_SETTINGS)
    assert isinstance(result, PipelineDone)
    assert (result.frame_count, result.held_frames, result.ball_frames, result.drawn_ball_frames) == (25, 0, 25, 25)
    assert (result.pass_count, result.shot_count) == (1, 0)
    demo = cv2.VideoCapture(str(result.demo_path))
    assert demo.get(cv2.CAP_PROP_FRAME_COUNT) == FRAME_COUNT and demo.get(cv2.CAP_PROP_FRAME_WIDTH) == 1400
    with result.events_path.open() as file:
        assert [row["kind"] for row in csv.DictReader(file)] == ["pass"]  # one pass, no shots
    with result.csv_path.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == FRAME_COUNT * 5
    frame0 = [r for r in rows if r["frame"] == "0"]
    teams = [r["team"] for r in frame0 if r["label"] == "player"]
    assert teams[0] == teams[1] != teams[2] == teams[3]  # red_a, red_b vs blue_a, blue_b
    assert (float(frame0[0]["x_ft"]), float(frame0[0]["y_ft"])) == pytest.approx((12.0, 20.0), abs=0.05)
    assert [r["is_owner"] for r in frame0 if r["label"] == "player"] == ["1", "0", "0", "0"]
    capture = cv2.VideoCapture(str(result.video_path))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == FRAME_COUNT
    capture.release()


def test_run_with_ignore_region_still_finds_the_pass(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    _synthetic_clip(clip)
    settings = PipelineSettings(image_sizes=(640,), ignore_regions=((0.0, 300.0, 640.0, 360.0),))
    result = run(clip, LANDMARKS, tmp_path / "out", ScriptedDetector(), "cpu", settings)
    assert isinstance(result, PipelineDone) and result.pass_count == 1 and result.held_frames == 0


def test_run_referees_stay_off_the_map(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    _synthetic_clip(clip)
    result = run(clip, LANDMARKS, tmp_path / "out", ScriptedDetector(with_referee=True), "cpu", TEST_SETTINGS)
    assert isinstance(result, PipelineDone)
    with result.csv_path.open() as file:
        players = [r for r in csv.DictReader(file) if r["frame"] == "0" and r["label"] == "player"]
    assert len(players) == len(PLAYER_BOXES)


def test_run_missing_video(tmp_path: Path) -> None:
    result = run(tmp_path / "none.mp4", LANDMARKS, tmp_path, ScriptedDetector(), "cpu", TEST_SETTINGS)
    assert result == VideoNotFound(tmp_path / "none.mp4")


def test_run_collinear_landmarks(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    _synthetic_clip(clip)
    names = (
        "left_baseline_near_corner",
        "left_three_corner_baseline_near",
        "left_lane_baseline_near",
        "left_lane_baseline_far",
    )
    on_baseline = LandmarkSet(0, names, ((0.0, 0.0), (0.0, 30.0), (0.0, 170.0), (0.0, 330.0)))
    assert run(clip, on_baseline, tmp_path / "out", ScriptedDetector(), "cpu", TEST_SETTINGS) == CollinearPoints(
        "pixel_points"
    )


def test_run_landmark_frame_past_end(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    _synthetic_clip(clip)
    late = LandmarkSet(100, LANDMARKS.names, LANDMARKS.pixels)
    assert run(clip, late, tmp_path / "out", ScriptedDetector(), "cpu", TEST_SETTINGS) == LandmarkFrameMissing(100)


def test_run_no_people_on_first_frame(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    _synthetic_clip(clip)
    result = run(clip, LANDMARKS, tmp_path / "out", ScriptedDetector(with_people=False), "cpu", TEST_SETTINGS)
    assert result == NoPlayersOnFirstFrame()


def test_postprocess_joins_tracks_by_jersey_number() -> None:
    near, far = CourtPlayer((10.0, 10.0), 0), CourtPlayer((40.0, 40.0), 0)  # 42 ft apart: too far to link by distance
    states = [
        replace(_tracked_state(0, (near,), BallNotDetected()), numbers=(6,)),
        replace(_tracked_state(1, (far,), BallNotDetected()), numbers=(6,)),
    ]
    processed, _ = postprocess(states, TEST_SETTINGS)
    assert processed[0].track_ids == processed[1].track_ids


def test_postprocess_ball_at_rim_is_not_held() -> None:
    under_rim = CourtPlayer((88.0, 25.0), 0)
    states = [
        replace(_tracked_state(i, (under_rim,), BallSeen((88.5, 25.0), BALL_BOX)), ball_at_hoop=True) for i in range(5)
    ]
    processed, events = postprocess(states, TEST_SETTINGS)
    assert events == [] and not any(isinstance(s.ball_path, HeldBy) for s in processed)


def test_postprocess_drops_impossible_ball() -> None:
    passer, far = CourtPlayer((10.0, 10.0), 0), CourtPlayer((40.0, 40.0), 0)
    states = [
        _tracked_state(i, (passer, far), BallSeen((10.5, 10.0) if i < 5 else (40.5, 40.0), BALL_BOX)) for i in range(8)
    ]
    processed, _ = postprocess(states, TEST_SETTINGS)
    assert all(not isinstance(s.ball_path, HeldBy) or s.ball_path.position_ft == (10.0, 10.0) for s in processed)


def test_postprocess_rim_ball_anchors_jump_check() -> None:
    wing = CourtPlayer((68.0, 40.0), 1)
    states = [
        replace(_tracked_state(0, (wing,), BallSeen((90.0, 30.0), BALL_BOX)), ball_at_hoop=True),
        *(_tracked_state(i, (wing,), BallSeen((68.5, 40.0), BALL_BOX)) for i in range(1, 4)),  # 24 ft from the rim
    ]
    processed, _ = postprocess(states, TEST_SETTINGS)
    assert not any(isinstance(s.ball_path, HeldBy) for s in processed)


def test_drop_extra_players_removes_short_tracks_from_full_team() -> None:
    players = tuple(CourtPlayer((float(i), 10.0), 0) for i in range(6))
    state = replace(_state(0, BallNotDetected(), players), numbers=(1, 2, 3, 4, 5, 6))
    long_state = replace(state, frame_index=1)
    states, kept, ids = drop_extra_players(
        [state, long_state],
        [players, players],
        [[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 99]],
        [None, None],
        TrackSettings(min_shown_track_frames=1),
    )
    assert ids == [[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]]
    assert len(kept[0]) == 5 and len(states[0].player_boxes) == 5
    assert states[0].numbers == (1, 2, 3, 4, 5)


def test_drop_extra_players_empty() -> None:
    assert drop_extra_players([], [], [], [], TrackSettings()) == ([], [], [])


def test_drop_extra_players_keeps_the_ball_holder() -> None:
    players = tuple(CourtPlayer((float(i), 10.0), 0) for i in range(6))
    state = _state(0, BallNotDetected(), players)
    _, _, ids = drop_extra_players(
        [state], [players], [[0, 1, 2, 3, 4, 5]], [5], TrackSettings(min_shown_track_frames=1)
    )
    assert 5 in ids[0] and len(ids[0]) == 5


def test_position_rows_label_hidden_players_as_inferred() -> None:
    state = replace(_state(0, BallNotDetected(), (CourtPlayer((1.0, 2.0), 0),)), hidden=(CourtPlayer((5.0, 6.0), 1),))
    rows = position_rows(state)
    assert [(r.label, r.team, r.is_owner) for r in rows] == [("player", 0, False), ("player_inferred", 1, False)]


def test_postprocess_places_a_player_who_was_hiding_behind_another() -> None:
    blocker, hider = CourtPlayer((10.0, 10.0), 0), CourtPlayer((12.0, 10.0), 0)
    short = replace(
        TEST_SETTINGS, hidden=HiddenSettings(min_track_frames=3), player_tracks=TrackSettings(min_shown_track_frames=3)
    )
    states = [_tracked_state(i, (blocker,) if i < 4 else (blocker, hider), BallNotDetected()) for i in range(8)]
    processed, _ = postprocess(states, short)
    assert [len(s.hidden) for s in processed] == [1, 1, 1, 1, 0, 0, 0, 0]
    assert processed[0].hidden[0] == CourtPlayer((12.0, 10.0), 0)


def test_drop_extra_players_removes_flickers_and_people_outside_the_court_unless_they_hold_the_ball() -> None:
    inside, outside = CourtPlayer((40.0, 25.0), 0), CourtPlayer((40.0, -4.0), 1)
    frames = [(inside, outside)] * 6
    states = [_state(i, BallNotDetected(), frames[i]) for i in range(6)]
    ids = [[0, 1]] * 6
    _, kept, kept_ids = drop_extra_players(states, frames, ids, [None] * 6, TrackSettings())
    assert kept_ids == [[0]] * 6 and all(len(k) == 1 for k in kept)
    _, _, held_ids = drop_extra_players(states, frames, ids, [1] * 6, TrackSettings())
    assert held_ids == ids


def test_event_row_describes_a_pass_and_a_shot() -> None:
    assert event_row(Pass(3, 9, 1, (1.0, 2.0), (3.0, 4.0))) == EventRow("pass", 1, 3, 9, (1.0, 2.0), (3.0, 4.0))
    assert event_row(Shot(4, 20, None, (1.0, 2.0), (5.25, 25.0))) == EventRow(
        "shot", None, 4, 20, (1.0, 2.0), (5.25, 25.0)
    )


def test_player_trails_follow_each_track_and_start_at_the_window() -> None:
    def tracked(index: int, positions: dict[int, tuple[float, float]]) -> FrameState:
        players = tuple(CourtPlayer(p, 0) for p in positions.values())
        return replace(_state(index, BallNotDetected(), players), track_ids=tuple(positions))

    states = [
        tracked(0, {5: (1.0, 1.0)}),
        tracked(1, {5: (2.0, 1.0), 6: (9.0, 9.0)}),
        tracked(2, {6: (9.5, 9.0), 5: (3.0, 1.0)}),
    ]
    assert player_trails(states, 2, 10) == [[(9.0, 9.0), (9.5, 9.0)], [(1.0, 1.0), (2.0, 1.0), (3.0, 1.0)]]
    assert player_trails(states, 2, 2) == [[(9.0, 9.0), (9.5, 9.0)], [(2.0, 1.0), (3.0, 1.0)]]
    untracked = [_state(0, BallNotDetected(), (CourtPlayer((1.0, 1.0), 0),))]
    assert player_trails(untracked, 0, 5) == [[]]

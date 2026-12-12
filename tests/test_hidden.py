"""Tests for court_map.hidden, using hand-built player positions."""

from __future__ import annotations

from collections import Counter

import pytest

from court_map.hidden import (
    FramePositions,
    HiddenSettings,
    find_stitches,
    infer_hidden,
    nearest_other,
    track_lifetimes_in,
    track_spans,
)
from court_map.teams import Team

SETTINGS = HiddenSettings(min_track_frames=2)
TEAM_OF: dict[int, Team] = {0: 0, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1}


def test_track_spans_and_lifetimes() -> None:
    frames: list[FramePositions] = [{0: (0.0, 0.0)}, {0: (0.0, 0.0), 1: (5.0, 5.0)}, {}, {1: (5.0, 5.0)}]
    assert track_spans(frames) == {0: (0, 1), 1: (1, 3)}
    assert track_lifetimes_in(frames) == Counter({0: 2, 1: 2})


def test_track_spans_empty() -> None:
    assert track_spans([]) == {}
    assert track_lifetimes_in([{}]) == Counter()


def test_nearest_other_picks_closest_within_reach_and_ignores_self() -> None:
    frame: FramePositions = {0: (0.0, 0.0), 1: (3.0, 0.0), 2: (2.0, 0.0)}
    assert nearest_other((0.0, 0.0), frame, 0, 5.0) == 2
    assert nearest_other((0.0, 0.0), frame, 0, 1.0) is None
    assert nearest_other((0.0, 0.0), {0: (0.0, 0.0)}, 0, 5.0) is None


def test_birth_beside_a_player_is_filled_behind_them_moving_with_them() -> None:
    # Player 1 appears at frame 3 two feet beside player 0, who walks right at 1 ft/frame.
    frames: list[FramePositions] = [{0: (10.0 + i, 20.0)} for i in range(3)]
    frames += [{0: (13.0 + i, 20.0), 1: (15.0 + i, 20.0)} for i in range(3)]
    hidden = infer_hidden(frames, {0: 0, 1: 0}, SETTINGS)
    assert [[h.position_ft for h in frame] for frame in hidden[:3]] == [[(12.0, 20.0)], [(13.0, 20.0)], [(14.0, 20.0)]]
    assert all(h.track_id == 1 and h.team == 0 for frame in hidden[:3] for h in frame)
    assert hidden[3:] == [[], [], []]


def test_death_beside_a_player_is_filled_after() -> None:
    frames: list[FramePositions] = [{0: (10.0, 20.0), 1: (12.0, 20.0)}] * 2 + [{0: (10.0, 20.0)}] * 2
    hidden = infer_hidden(frames, {0: 0, 1: 0}, SETTINGS)
    assert [[h.position_ft for h in frame] for frame in hidden[2:]] == [[(12.0, 20.0)], [(12.0, 20.0)]]


def test_track_born_in_open_court_is_not_filled() -> None:
    frames: list[FramePositions] = [{0: (10.0, 20.0)}] * 2 + [{0: (10.0, 20.0), 1: (40.0, 20.0)}] * 2
    assert infer_hidden(frames, {0: 0, 1: 0}, SETTINGS) == [[], [], [], []]


def test_nothing_is_placed_when_the_team_is_full() -> None:
    full = {i: (float(i), 0.0) for i in range(1, 6)}
    frames: list[FramePositions] = [dict(full) for _ in range(2)] + [{**full, 6: (1.5, 0.0)}] * 2
    assert infer_hidden(frames, TEAM_OF, SETTINGS)[:2] == [[], []]


def test_fill_stops_when_the_other_player_is_gone() -> None:
    frames: list[FramePositions] = [{}, {0: (10.0, 20.0)}] + [{0: (10.0, 20.0), 1: (12.0, 20.0)}] * 2
    frames[0] = {2: (50.0, 5.0)}
    assert infer_hidden(frames, {0: 0, 1: 0, 2: 0}, SETTINGS)[0] == []


def test_fill_is_limited_to_max_fill_frames() -> None:
    frames: list[FramePositions] = [{0: (10.0, 20.0)} for _ in range(6)] + [{0: (10.0, 20.0), 1: (12.0, 20.0)}] * 2
    hidden = infer_hidden(frames, {0: 0, 1: 0}, HiddenSettings(min_track_frames=2, max_fill_frames=3))
    assert [len(frame) for frame in hidden] == [0, 0, 0, 1, 1, 1, 0, 0]


def test_short_fragments_are_not_filled() -> None:
    frames: list[FramePositions] = [{0: (10.0, 20.0)}] * 3 + [{0: (10.0, 20.0), 1: (12.0, 20.0)}]
    assert infer_hidden(frames, {0: 0, 1: 0}, HiddenSettings(min_track_frames=5)) == [[], [], [], []]


def test_stitch_walks_a_gap_between_two_pieces_hidden_beside_others() -> None:
    # Player 1 is beside player 0 when they vanish at frame 1 and again when they reappear at frame 5.
    beside: list[FramePositions] = [{0: (10.0, 20.0), 1: (12.0, 20.0)}] * 2
    apart: list[FramePositions] = [{0: (10.0, 20.0)}] * 3
    back: list[FramePositions] = [{0: (10.0, 20.0), 2: (12.0, 20.0)}] * 2
    frames = beside + apart + back
    assert find_stitches(frames, {0: 0, 1: 0, 2: 0}, SETTINGS) == [(1, 2)]
    hidden = infer_hidden(frames, {0: 0, 1: 0, 2: 0}, SETTINGS)
    assert [len(frame) for frame in hidden] == [0, 0, 1, 1, 1, 0, 0]


def test_stitch_requires_same_team_reach_and_occlusion() -> None:
    beside: list[FramePositions] = [{0: (10.0, 20.0), 1: (12.0, 20.0)}] * 2
    apart: list[FramePositions] = [{0: (10.0, 20.0)}] * 3
    back: list[FramePositions] = [{0: (10.0, 20.0), 2: (12.0, 20.0)}] * 2
    assert find_stitches(beside + apart + back, {0: 0, 1: 0, 2: 1}, SETTINGS) == []  # different teams
    far: list[FramePositions] = [{0: (10.0, 20.0), 2: (60.0, 20.0)}] * 2
    assert find_stitches(beside + apart + far, {0: 0, 1: 0, 2: 0}, SETTINGS) == []  # too far
    open_court: list[FramePositions] = [{0: (10.0, 20.0), 2: (12.0, 40.0)}] * 2
    assert find_stitches(beside + apart + open_court, {0: 0, 1: 0, 2: 0}, SETTINGS) == []  # not beside anyone


def test_stitch_gap_longer_than_limit_is_not_joined() -> None:
    beside: list[FramePositions] = [{0: (10.0, 20.0), 1: (12.0, 20.0)}] * 2
    apart: list[FramePositions] = [{0: (10.0, 20.0)}] * 10
    back: list[FramePositions] = [{0: (10.0, 20.0), 2: (12.0, 20.0)}] * 2
    assert (
        find_stitches(
            beside + apart + back, {0: 0, 1: 0, 2: 0}, HiddenSettings(min_track_frames=2, stitch_max_gap_frames=5)
        )
        == []
    )


@pytest.mark.parametrize("frames", [[], [{}]])
def test_infer_hidden_with_nothing_to_place(frames: list[FramePositions]) -> None:
    assert infer_hidden(frames, {}, SETTINGS) == [[] for _ in frames]


def test_tracks_without_a_team_are_never_placed() -> None:
    frames: list[FramePositions] = [{0: (10.0, 20.0)}] * 2 + [{0: (10.0, 20.0), 1: (12.0, 20.0)}] * 2
    assert infer_hidden(frames, {0: 0}, SETTINGS) == [[], [], [], []]

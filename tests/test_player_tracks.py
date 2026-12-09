"""Tests for court_map.player_tracks, using hand-built player positions."""

from __future__ import annotations

from collections import Counter

import pytest

from court_map.passes import CourtPlayer
from court_map.player_tracks import (
    TrackSettings,
    assign_track_ids,
    bystander_tracks,
    keep_team_limit,
    majority_vote,
    smooth_positions,
    smooth_teams,
    track_lifetimes,
)
from court_map.teams import Team

SETTINGS = TrackSettings()


def test_assign_track_ids_follows_moving_players() -> None:
    frames = [(0, [(10.0, 10.0), (30.0, 10.0)]), (1, [(30.5, 10.0), (10.5, 10.0)])]
    assert assign_track_ids(frames, SETTINGS) == [[0, 1], [1, 0]]


def test_assign_track_ids_far_jump_starts_new_track() -> None:
    frames = [(0, [(10.0, 10.0)]), (1, [(20.0, 10.0)])]  # 10 ft in 1 frame > 3 + 1 ft
    assert assign_track_ids(frames, SETTINGS) == [[0], [1]]


def test_assign_track_ids_reach_grows_with_gap() -> None:
    frames = [(0, [(10.0, 10.0)]), (10, [(23.0, 10.0)])]  # 13 ft = 3 ft slack + 10 frames x 1 ft
    assert assign_track_ids(frames, SETTINGS) == [[0], [0]]


def test_assign_track_ids_track_expires_after_gap() -> None:
    frames = [(0, [(10.0, 10.0)]), (16, [(10.0, 10.0)])]
    assert assign_track_ids(frames, SETTINGS) == [[0], [1]]


def test_assign_track_ids_closest_pair_wins() -> None:
    # Both players are within reach of track 0; the closer one keeps it.
    frames = [(0, [(10.0, 10.0)]), (1, [(12.0, 10.0), (10.5, 10.0)])]
    assert assign_track_ids(frames, SETTINGS) == [[0], [1, 0]]


def test_assign_track_ids_empty() -> None:
    assert assign_track_ids([], SETTINGS) == []
    assert assign_track_ids([(0, []), (1, [])], SETTINGS) == [[], []]


def test_majority_vote_picks_most_votes_and_ignores_none() -> None:
    votes: list[list[int | None]] = [[1], [1], [0], [None]]
    assert majority_vote([[0], [0], [0], [0]], votes) == {0: 1}


def test_majority_vote_tie_and_no_votes_left_out() -> None:
    assert majority_vote([[0, 1], [0, 1]], [[0, None], [1, None]]) == {}


def test_smooth_teams_fixes_a_one_frame_flip() -> None:
    frames = [[CourtPlayer((10.0, 10.0), 1 if i == 2 else 0)] for i in range(5)]
    assert [players[0].team for players in smooth_teams(frames, [[0]] * 5)] == [0, 0, 0, 0, 0]


def test_smooth_teams_keeps_positions_and_unclear_teams() -> None:
    frames = [[CourtPlayer((10.0, 10.0), None)], [CourtPlayer((10.0, 10.0), None)]]
    assert smooth_teams(frames, [[0], [0]]) == [(CourtPlayer((10.0, 10.0), None),), (CourtPlayer((10.0, 10.0), None),)]


def test_smooth_teams_separate_tracks_vote_separately() -> None:
    frames = [[CourtPlayer((1.0, 1.0), 0), CourtPlayer((9.0, 9.0), 1)]] * 3
    assert smooth_teams(frames, [[0, 1]] * 3)[0] == (CourtPlayer((1.0, 1.0), 0), CourtPlayer((9.0, 9.0), 1))


def test_track_lifetimes_counts_frames() -> None:
    assert track_lifetimes([[0, 1], [0], []]) == Counter({0: 2, 1: 1})
    assert track_lifetimes([]) == Counter()


def test_keep_team_limit_drops_shortest_tracks_of_overfull_team() -> None:
    teams: list[Team | None] = [0, 0, 0, 1, None]
    keep = keep_team_limit(teams, [10, 11, 12, 13, 14], Counter({10: 50, 11: 2, 12: 40, 13: 1, 14: 1}), 2, None)
    assert keep == [True, False, True, True, True]


def test_keep_team_limit_under_limit_and_empty() -> None:
    assert keep_team_limit([0, 1], [0, 1], Counter({0: 1, 1: 1}), 5, None) == [True, True]
    assert keep_team_limit([], [], Counter(), 5, None) == []


def test_keep_team_limit_tie_keeps_earlier_player() -> None:
    assert keep_team_limit([0, 0], [3, 4], Counter({3: 5, 4: 5}), 1, None) == [True, False]


def test_keep_team_limit_never_drops_protected_track() -> None:
    assert keep_team_limit([0, 0], [3, 4], Counter({3: 50, 4: 1}), 1, 4) == [False, True]


def _at(x: float) -> tuple[CourtPlayer]:
    return (CourtPlayer((x, 10.0), 0),)


def test_smooth_positions_averages_a_jittery_track_and_keeps_teams() -> None:
    frames = [_at(10.0), _at(12.0), _at(10.0), _at(12.0), _at(10.0)]
    smoothed = smooth_positions(frames, [[0]] * 5, 1)
    assert [p[0].position_ft[0] for p in smoothed] == pytest.approx([11.0, 32 / 3, 34 / 3, 32 / 3, 11.0])
    assert all(p[0].team == 0 and p[0].position_ft[1] == 10.0 for p in smoothed)


def test_smooth_positions_leaves_steady_motion_alone() -> None:
    frames = [_at(10.0 + i) for i in range(7)]
    smoothed = smooth_positions(frames, [[0]] * 7, 2)
    assert [p[0].position_ft[0] for p in smoothed][2:5] == pytest.approx([12.0, 13.0, 14.0])


def test_smooth_positions_tracks_are_independent_and_gaps_are_skipped() -> None:
    frames = [(CourtPlayer((0.0, 0.0), 0), CourtPlayer((50.0, 0.0), 1)), (CourtPlayer((2.0, 0.0), 0),), ()]
    smoothed = smooth_positions(frames, [[0, 1], [0], []], 1)
    assert smoothed[0][1].position_ft == (50.0, 0.0)
    assert smoothed[0][0].position_ft == (1.0, 0.0) and smoothed[1][0].position_ft == (1.0, 0.0)
    assert smoothed[2] == ()


def test_smooth_positions_zero_window_and_empty() -> None:
    frames = [_at(1.0), _at(5.0)]
    assert smooth_positions(frames, [[0], [0]], 0) == [tuple(f) for f in frames]
    assert smooth_positions([], [], 3) == []


def test_bystander_tracks_flickers_and_people_outside_the_court() -> None:
    inside, outside = (40.0, 25.0), (40.0, -3.0)
    positions = [[inside, inside, outside, (10.0, 10.0)]] * 6 + [[inside, outside]] * 2
    track_ids = [[0, 1, 2, 3]] * 6 + [[0, 2]] * 2
    settings = TrackSettings(min_shown_track_frames=5, max_outside_fraction=0.5)
    # track 3 is seen in 6 frames inside (kept); track 2 is outside in every frame (bystander)
    assert bystander_tracks(positions, track_ids, settings) == {2}
    assert bystander_tracks(positions[:2], track_ids[:2], settings) == {0, 1, 2, 3}  # all under 5 frames


def test_bystander_tracks_mostly_inside_is_kept_and_empty_input() -> None:
    settings = TrackSettings(min_shown_track_frames=1, max_outside_fraction=0.5)
    positions = [[(40.0, 25.0)], [(40.0, 25.0)], [(40.0, -3.0)]]  # outside 1 of 3 frames
    assert bystander_tracks(positions, [[0], [0], [0]], settings) == set()
    assert bystander_tracks([], [], settings) == set()

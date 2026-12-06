"""Tests for court_map.passes, using hand-built owners and holds."""

from __future__ import annotations

import pytest

from court_map.passes import (
    CourtPlayer,
    Hold,
    NoPlayerNearBall,
    NoPlayers,
    Owner,
    Pass,
    PassSettings,
    Shot,
    ball_owner,
    detect_events,
    distance_ft,
    find_holds,
    is_pass,
    nearest_basket,
)
from court_map.teams import Team

SETTINGS = PassSettings()


def _owner(x: float, y: float, team: Team | None = 0) -> Owner:
    return Owner(player_index=0, position_ft=(x, y), team=team, distance_ft=1.0)


def _hold(
    track: int, first: int, last: int, x: float, y: float, team: Team | None = 0, end: tuple[float, float] | None = None
) -> Hold:
    """A hold at (x, y), or moving from (x, y) to ``end``."""
    return Hold(track, team, first, last, (x, y), end or (x, y), last - first + 1)


def _owned(frames: list[int], track: int, x: float = 10.0) -> list[tuple[int, int, Owner]]:
    return [(f, track, _owner(x, 10.0)) for f in frames]


def test_distance_ft_known_triangle() -> None:
    assert distance_ft((0.0, 0.0), (3.0, 4.0)) == pytest.approx(5.0)


def test_distance_ft_same_point() -> None:
    assert distance_ft((10.0, 10.0), (10.0, 10.0)) == 0.0


def test_ball_owner_picks_nearest_player() -> None:
    players = [CourtPlayer((10.0, 10.0), 0), CourtPlayer((20.0, 20.0), 1)]
    assert ball_owner((19.0, 20.0), players, SETTINGS) == Owner(1, (20.0, 20.0), 1, 1.0)


def test_ball_owner_at_cutoff_owns() -> None:
    result = ball_owner((14.0, 10.0), [CourtPlayer((10.0, 10.0), 0)], SETTINGS)
    assert isinstance(result, Owner) and result.distance_ft == 4.0


def test_ball_owner_too_far() -> None:
    result = ball_owner((15.0, 10.0), [CourtPlayer((10.0, 10.0), 0)], SETTINGS)
    assert result == NoPlayerNearBall(nearest_distance_ft=5.0, max_owner_distance_ft=4.0)


def test_ball_owner_no_players() -> None:
    assert ball_owner((0.0, 0.0), [], SETTINGS) == NoPlayers()


def test_ball_owner_referee_can_be_nearest() -> None:
    result = ball_owner((10.0, 10.0), [CourtPlayer((10.0, 11.0), None)], SETTINGS)
    assert isinstance(result, Owner) and result.team is None


def test_find_holds_groups_by_track_and_drops_short() -> None:
    owned = [*_owned([0, 1, 2], track=0), *_owned([5], track=1), *_owned([8, 9], track=2)]
    assert find_holds(owned, SETTINGS) == [Hold(0, 0, 0, 2, (10.0, 10.0), (10.0, 10.0), 3)]


def test_find_holds_spans_missing_frames_and_sorts() -> None:
    owned = [*_owned([20], track=0, x=12.0), *_owned([0, 10], track=0)]
    assert find_holds(owned, SETTINGS) == [Hold(0, 0, 0, 20, (10.0, 10.0), (12.0, 10.0), 3)]


def test_find_holds_long_gap_splits() -> None:
    owned = _owned([0, 1, 2, 50, 51, 52], track=0)  # 48-frame gap > max_flight_frames
    assert [(h.first_frame, h.last_frame) for h in find_holds(owned, SETTINGS)] == [(0, 2), (50, 52)]


def test_find_holds_empty() -> None:
    assert find_holds([], SETTINGS) == []


def test_is_pass_teammate() -> None:
    assert is_pass(_hold(0, 0, 2, 10, 10), _hold(1, 12, 14, 30, 10), SETTINGS)  # 20 ft in 10 frames


def test_is_pass_rejects_same_player_other_team_and_unknown_team() -> None:
    assert not is_pass(_hold(0, 0, 2, 10, 10), _hold(0, 12, 14, 30, 10), SETTINGS)
    assert not is_pass(_hold(0, 0, 2, 10, 10, 0), _hold(1, 12, 14, 30, 10, 1), SETTINGS)
    assert not is_pass(_hold(0, 0, 2, 10, 10, None), _hold(1, 12, 14, 30, 10, None), SETTINGS)


def test_is_pass_distance_bounds() -> None:
    assert not is_pass(_hold(0, 0, 2, 10, 10), _hold(1, 6, 8, 17, 10), SETTINGS)  # 7 ft < 8 ft
    assert is_pass(_hold(0, 0, 2, 10, 10), _hold(1, 6, 8, 18, 10), SETTINGS)  # exactly 8 ft
    assert is_pass(_hold(0, 0, 2, 10, 10), _hold(1, 12, 14, 30, 10), SETTINGS)  # exactly 2 ft/frame
    assert not is_pass(_hold(0, 0, 2, 10, 10), _hold(1, 11, 13, 30, 10), SETTINGS)  # 2.2 ft/frame


def test_is_pass_rejects_too_long_gap() -> None:
    assert not is_pass(_hold(0, 0, 2, 0, 0), _hold(1, 48, 50, 90, 0), SETTINGS)


def test_nearest_basket() -> None:
    assert nearest_basket((20.0, 10.0)) == (5.25, 25.0)
    assert nearest_basket((80.0, 40.0)) == (88.75, 25.0)
    assert nearest_basket((47.0, 25.0)) == (5.25, 25.0)  # tie goes left


def test_detect_events_pass() -> None:
    events = detect_events([_hold(0, 0, 2, 10, 10), _hold(1, 12, 14, 30, 10)], [], SETTINGS)
    assert events == [Pass(2, 12, 0, (10.0, 10.0), (30.0, 10.0))]


def test_detect_events_ball_at_hoop_is_a_shot_not_a_pass() -> None:
    holds = [_hold(0, 0, 2, 80, 20), _hold(1, 30, 32, 85, 25)]
    assert detect_events(holds, [20], SETTINGS) == [Shot(2, 20, 0, (80.0, 20.0), (88.75, 25.0))]


def test_detect_events_shot_with_no_later_hold() -> None:
    assert detect_events([_hold(0, 0, 2, 80, 20)], [40], SETTINGS) == [Shot(2, 40, 0, (80.0, 20.0), (88.75, 25.0))]


def test_detect_events_hoop_too_late_or_before_is_ignored() -> None:
    assert detect_events([_hold(0, 10, 12, 80, 20)], [5, 58], SETTINGS) == []  # 58 > 12 + 45


def test_detect_events_hoop_after_next_hold_belongs_to_next_holder() -> None:
    holds = [_hold(0, 0, 2, 10, 10), _hold(1, 12, 14, 30, 10)]
    assert detect_events(holds, [20], SETTINGS) == [
        Pass(2, 12, 0, (10.0, 10.0), (30.0, 10.0)),
        Shot(14, 20, 0, (30.0, 10.0), (5.25, 25.0)),
    ]


def test_detect_events_turnover_and_same_player_are_neither() -> None:
    assert detect_events([_hold(0, 0, 2, 10, 10, 0), _hold(1, 12, 14, 30, 10, 1)], [], SETTINGS) == []
    assert detect_events([_hold(0, 0, 2, 10, 10), _hold(0, 12, 14, 30, 10)], [], SETTINGS) == []


def test_detect_events_empty() -> None:
    assert detect_events([], [5], SETTINGS) == []


def test_detect_events_hold_under_the_rim_is_not_a_shot() -> None:
    near = _hold(0, 0, 2, 87.0, 25.0)  # 1.75 ft from the basket
    assert detect_events([near], [10], SETTINGS) == []
    edge = _hold(0, 0, 2, 84.75, 25.0)  # exactly 4 ft
    assert detect_events([edge], [10], SETTINGS) == [Shot(2, 10, 0, (84.75, 25.0), (88.75, 25.0))]

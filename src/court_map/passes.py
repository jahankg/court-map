"""Find who has the ball each frame and detect passes between teammates.

All positions are court coordinates in feet. Frame counts assume the clip's
own frame rate; the default settings are tuned for 30 fps.

Players are linked across frames into tracks (see ``player_tracks``), so a
pass is the ball moving from one tracked player to a teammate. A shot is the
ball leaving a holder and being seen at the hoop.

Ball detections on broadcast video are sparse and noisy (heads mistaken for
the ball, a ball in the air projected to the wrong floor spot). Two checks
guard against that: an owner must hold the ball for several ball frames to
count, and a pass may not move the ball faster than a real pass can.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from court_map.court import BASKET_OFFSET_FT, COURT_LENGTH_FT, COURT_WIDTH_FT
from court_map.teams import Team

CourtPoint = tuple[float, float]


@dataclass(frozen=True)
class PassSettings:
    """Thresholds for possession and pass detection.

    Attributes:
        max_owner_distance_ft: A player within this distance of the ball owns it, feet.
        min_pass_distance_ft: Shortest pass counted, feet; filters hand-offs and jitter.
        max_flight_frames: Longest gap without an owner that still links passer and
            receiver, or holder and hoop, frames (45 = 1.5 s at 30 fps).
        max_ball_speed_ft_per_frame: Fastest a pass can travel, feet per frame
            (2.0 = 60 ft/s at 30 fps, above the hardest NBA passes).
        min_owner_frames: Ball frames a player must hold the ball for to count
            as an owner; shorter holds are treated as detection noise.
        min_shot_distance_ft: Closest to the basket a shot can start, feet; a player handling the ball
            under the rim (after a make, a tap or a toss) is not shooting.
    """

    max_owner_distance_ft: float = 4.0
    min_pass_distance_ft: float = 8.0
    max_flight_frames: int = 45
    max_ball_speed_ft_per_frame: float = 2.0
    min_owner_frames: int = 3
    min_shot_distance_ft: float = 4.0


@dataclass(frozen=True)
class CourtPlayer:
    """A player's court position in one frame.

    Attributes:
        position_ft: (x_ft, y_ft).
        team: 0 or 1, or None for a person with no team (referee, unmatched color).
    """

    position_ft: CourtPoint
    team: Team | None


@dataclass(frozen=True)
class Owner:
    """The player who has the ball this frame.

    Attributes:
        player_index: Index of the player in the frame's player list.
        position_ft: The player's (x_ft, y_ft).
        team: The player's team, or None.
        distance_ft: Distance from player to ball, feet.
    """

    player_index: int
    position_ft: CourtPoint
    team: Team | None
    distance_ft: float


@dataclass(frozen=True)
class BallNotDetected:
    """The ball was not found in this frame."""


@dataclass(frozen=True)
class NoPlayers:
    """The ball was found but no players were on court."""


@dataclass(frozen=True)
class NoPlayerNearBall:
    """The ball is loose or in flight: every player is too far from it.

    Attributes:
        nearest_distance_ft: Distance to the closest player, feet.
        max_owner_distance_ft: The ownership cutoff, feet.
    """

    nearest_distance_ft: float
    max_owner_distance_ft: float


type OwnerResult = Owner | BallNotDetected | NoPlayers | NoPlayerNearBall


@dataclass(frozen=True)
class FramePossession:
    """Possession in one frame.

    Attributes:
        frame_index: 0-based frame number.
        owner: Who has the ball, or why nobody does.
    """

    frame_index: int
    owner: OwnerResult


@dataclass(frozen=True)
class Pass:
    """A completed pass between teammates.

    Attributes:
        start_frame: Last frame the passer had the ball.
        end_frame: First frame the receiver had it.
        team: The passing team.
        from_ft: Passer position at release, (x_ft, y_ft).
        to_ft: Receiver position at the catch, (x_ft, y_ft).
    """

    start_frame: int
    end_frame: int
    team: Team
    from_ft: CourtPoint
    to_ft: CourtPoint


@dataclass(frozen=True)
class Shot:
    """A shot: the ball left a holder and was next seen at the hoop.

    Attributes:
        start_frame: Last frame the shooter held the ball.
        end_frame: First frame the ball was seen at the hoop.
        team: The shooter's team, or None.
        from_ft: Shooter position at release, (x_ft, y_ft).
        to_ft: The basket shot at, (x_ft, y_ft) on the floor.
    """

    start_frame: int
    end_frame: int
    team: Team | None
    from_ft: CourtPoint
    to_ft: CourtPoint


@dataclass(frozen=True)
class Hold:
    """A stretch of frames in which one tracked player has the ball.

    Attributes:
        track_id: The holder's track id (see ``player_tracks``).
        team: The holder's team, or None.
        first_frame: First frame the holder had the ball.
        last_frame: Last frame the holder had the ball.
        first_position_ft: Holder position at first_frame, (x_ft, y_ft).
        last_position_ft: Holder position at last_frame, (x_ft, y_ft).
        owner_frames: Frames in the hold where the ball was detected with the holder.
    """

    track_id: int
    team: Team | None
    first_frame: int
    last_frame: int
    first_position_ft: CourtPoint
    last_position_ft: CourtPoint
    owner_frames: int


def distance_ft(first: CourtPoint, second: CourtPoint) -> float:
    """Return the straight-line distance between two court points.

    Args:
        first: (x_ft, y_ft).
        second: (x_ft, y_ft).

    Returns:
        Distance, feet.
    """
    return math.dist(first, second)


def ball_owner(ball_ft: CourtPoint, players: Sequence[CourtPlayer], settings: PassSettings) -> OwnerResult:
    """Find the player who has the ball: the nearest one, if close enough.

    Args:
        ball_ft: Ball position (x_ft, y_ft). A ball in the air projects to the
            floor below its pixel position, so it reads farther from players.
        players: Players on court this frame.
        settings: Uses ``max_owner_distance_ft``.

    Returns:
        Owner for the nearest player within the cutoff.
        NoPlayers if the list is empty.
        NoPlayerNearBall if the nearest player is beyond the cutoff.
    """
    if not players:
        return NoPlayers()
    distances = [distance_ft(ball_ft, player.position_ft) for player in players]
    nearest = min(range(len(players)), key=distances.__getitem__)
    if distances[nearest] > settings.max_owner_distance_ft:
        return NoPlayerNearBall(distances[nearest], settings.max_owner_distance_ft)
    player = players[nearest]
    return Owner(nearest, player.position_ft, player.team, distances[nearest])


def find_holds(owned: Sequence[tuple[int, int, Owner]], settings: PassSettings) -> list[Hold]:
    """Group ball-owner frames into holds by tracked player.

    Consecutive owner frames with the same track id, at most
    ``max_flight_frames`` apart, form one hold. Holds with fewer than
    ``min_owner_frames`` owner frames are dropped as detection noise.

    Args:
        owned: (frame_index, track_id, owner) for each frame with an owner, in any order.
        settings: Uses ``min_owner_frames`` and ``max_flight_frames``.

    Returns:
        Holds in frame order; empty if none is long enough.
    """
    holds: list[Hold] = []
    group: list[tuple[int, int, Owner]] = []

    def close_group() -> None:
        if len(group) >= settings.min_owner_frames:
            (first_frame, track_id, first), (last_frame, _, last) = group[0], group[-1]
            holds.append(
                Hold(track_id, first.team, first_frame, last_frame, first.position_ft, last.position_ft, len(group))
            )

    for entry in sorted(owned, key=lambda item: item[0]):
        frame_index, track_id, _ = entry
        if group and (track_id != group[-1][1] or frame_index - group[-1][0] > settings.max_flight_frames):
            close_group()
            group = []
        group.append(entry)
    close_group()
    return holds


def is_pass(previous: Hold, current: Hold, settings: PassSettings) -> bool:
    """Decide whether the ball moving from one hold to the next was a pass to a teammate.

    Args:
        previous: The earlier hold.
        current: The next hold.
        settings: Pass thresholds.

    Returns:
        True when the holders are different players of the same known team,
        the gap is within ``max_flight_frames``, and the ball moved at least
        ``min_pass_distance_ft`` without flying faster than ``max_ball_speed_ft_per_frame``.
    """
    gap_frames = current.first_frame - previous.last_frame
    if previous.team is None or previous.team != current.team or previous.track_id == current.track_id:
        return False
    if gap_frames > settings.max_flight_frames:
        return False
    moved_ft = distance_ft(previous.last_position_ft, current.first_position_ft)
    return settings.min_pass_distance_ft <= moved_ft <= settings.max_ball_speed_ft_per_frame * gap_frames


def nearest_basket(point_ft: CourtPoint) -> CourtPoint:
    """Return the basket nearer to a court point.

    Args:
        point_ft: (x_ft, y_ft).

    Returns:
        The basket center projected on the floor, (x_ft, y_ft).
    """
    left, right = (BASKET_OFFSET_FT, COURT_WIDTH_FT / 2), (COURT_LENGTH_FT - BASKET_OFFSET_FT, COURT_WIDTH_FT / 2)
    return left if distance_ft(point_ft, left) <= distance_ft(point_ft, right) else right


def detect_events(holds: Sequence[Hold], hoop_frames: Sequence[int], settings: PassSettings) -> list[Pass | Shot]:
    """Label what happened to the ball after each hold: a shot, a pass, or neither.

    A hold ends in a shot when the ball is seen at the hoop from the hold's
    last frame up to the next hold (or ``max_flight_frames`` later), and the
    hold ended at least ``min_shot_distance_ft`` from the basket. Otherwise
    it ends in a pass when ``is_pass`` accepts the move to the next hold.
    Turnovers, rebounds and dribbles by the same player are neither.

    Args:
        holds: Holds in frame order (see ``find_holds``).
        hoop_frames: Frames in which the ball was detected at a hoop.
        settings: Pass thresholds.

    Returns:
        Passes and shots in frame order; empty if there are none.
    """
    events: list[Pass | Shot] = []
    for index, hold in enumerate(holds):
        following = holds[index + 1] if index + 1 < len(holds) else None
        window_end = hold.last_frame + settings.max_flight_frames
        if following is not None:
            window_end = min(window_end, following.first_frame)
        at_hoop = sorted(f for f in hoop_frames if hold.last_frame <= f <= window_end)
        basket = nearest_basket(hold.last_position_ft)
        if at_hoop and distance_ft(hold.last_position_ft, basket) >= settings.min_shot_distance_ft:
            events.append(Shot(hold.last_frame, at_hoop[0], hold.team, hold.last_position_ft, basket))
        elif following is not None and hold.team is not None and is_pass(hold, following, settings):
            events.append(
                Pass(
                    hold.last_frame,
                    following.first_frame,
                    hold.team,
                    hold.last_position_ft,
                    following.first_position_ft,
                )
            )
    return events

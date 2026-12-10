"""Fill in the ball's position on frames where it was not detected.

The ball is found in only a fraction of broadcast frames. Between those, it
is with whoever holds it: during a hold the ball follows the holder's track;
after a hold it stays with the holder until it must leave to reach the next
holder (or the basket, for a shot) at a realistic speed, then flies there in
a straight line. The result is a seamless ball on the map.

Positions are (x_ft, y_ft) court feet; times are frame indexes.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass

from court_map.passes import CourtPoint, Hold, Pass, Shot, distance_ft


@dataclass(frozen=True)
class BallPathSettings:
    """Animation speeds for the inferred ball.

    Attributes:
        pass_speed_ft_per_frame: Speed of an inferred pass, feet per frame (1.2 = 36 ft/s at 30 fps).
        shot_speed_ft_per_frame: Floor speed of an inferred shot, feet per frame (0.8 = 24 ft/s at 30 fps).
        max_link_frames: Longest gap between two holds that is still bridged, frames (90 = 3 s at 30 fps).
        max_ball_speed_ft_per_frame: Fastest a detected ball can really move, feet per frame (2.5 = 75 ft/s at
            30 fps); a detection needing more is a false one.
        jump_slack_ft: Extra distance allowed for projection jitter, feet.
    """

    pass_speed_ft_per_frame: float = 1.2
    shot_speed_ft_per_frame: float = 0.8
    max_link_frames: int = 90
    max_ball_speed_ft_per_frame: float = 2.5
    jump_slack_ft: float = 3.0


@dataclass(frozen=True)
class TrackedFrame:
    """What ``infer_ball_path`` needs from one frame.

    Attributes:
        frame_index: 0-based frame number.
        track_positions: Track id -> (x_ft, y_ft) for each player seen this frame.
        detected_ball_ft: The detected ball's court position, if the ball was found on court.
    """

    frame_index: int
    track_positions: dict[int, CourtPoint]
    detected_ball_ft: CourtPoint | None


@dataclass(frozen=True)
class HeldBy:
    """A player has the ball; it is drawn at their position.

    Attributes:
        track_id: The holder's track id.
        position_ft: (x_ft, y_ft).
    """

    track_id: int
    position_ft: CourtPoint


@dataclass(frozen=True)
class InFlight:
    """The ball is between a holder and the next holder or the basket.

    Attributes:
        position_ft: (x_ft, y_ft), interpolated.
    """

    position_ft: CourtPoint


@dataclass(frozen=True)
class DetectedOnly:
    """The ball was detected, but no hold explains it.

    Attributes:
        position_ft: (x_ft, y_ft) of the detection.
    """

    position_ft: CourtPoint


@dataclass(frozen=True)
class NoBall:
    """The ball was not detected and cannot be inferred."""


type BallPathPoint = HeldBy | InFlight | DetectedOnly | NoBall

_TrackHistory = dict[int, tuple[list[int], list[CourtPoint]]]


def drop_ball_jumps(detections: Sequence[tuple[int, CourtPoint]], settings: BallPathSettings) -> set[int]:
    """Find the ball detections that are physically possible.

    Walks forward from the first detection and keeps each one the ball could
    reach from the last kept one, at most max_ball_speed per frame plus slack.
    A false ball (a head, a shoe) far from the play is dropped.

    Args:
        detections: (frame index, ball court position) in frame order.
        settings: Speed cap and slack.

    Returns:
        The frame indices of the detections kept. Empty for no detections.
    """
    kept: set[int] = set()
    last: tuple[int, CourtPoint] | None = None
    for frame_index, position in detections:
        if last is not None:
            reach_ft = settings.max_ball_speed_ft_per_frame * (frame_index - last[0]) + settings.jump_slack_ft
            if distance_ft(last[1], position) > reach_ft:
                continue
        kept.add(frame_index)
        last = (frame_index, position)
    return kept


def build_history(frames: Sequence[TrackedFrame]) -> _TrackHistory:
    """Collect each track's positions over time.

    Args:
        frames: All frames, frame indexes increasing.

    Returns:
        Track id -> (frame indexes, positions), both in frame order.
    """
    history: _TrackHistory = {}
    for frame in frames:
        for track_id, position in frame.track_positions.items():
            frame_list, position_list = history.setdefault(track_id, ([], []))
            frame_list.append(frame.frame_index)
            position_list.append(position)
    return history


def track_position(history: _TrackHistory, track_id: int, frame_index: int) -> CourtPoint:
    """Return where a track is at a frame: its latest position at or before it, else its first.

    Args:
        history: From ``build_history``; must contain track_id.
        track_id: The track.
        frame_index: The frame asked about.

    Returns:
        (x_ft, y_ft).
    """
    frame_list, position_list = history[track_id]
    index = bisect.bisect_right(frame_list, frame_index) - 1
    return position_list[max(index, 0)]


def interpolate(start: CourtPoint, end: CourtPoint, fraction: float) -> CourtPoint:
    """Return the point a fraction of the way from start to end.

    Args:
        start: (x_ft, y_ft) at fraction 0.
        end: (x_ft, y_ft) at fraction 1.
        fraction: In [0, 1].

    Returns:
        (x_ft, y_ft).
    """
    return (start[0] + (end[0] - start[0]) * fraction, start[1] + (end[1] - start[1]) * fraction)


def release_frame(hold_end: int, arrival: int, start: CourtPoint, end: CourtPoint, speed_ft_per_frame: float) -> int:
    """Return when the ball must leave to arrive on time at a given speed.

    Args:
        hold_end: Last frame the holder certainly had the ball.
        arrival: Frame the ball arrives.
        start: Where it leaves from, (x_ft, y_ft).
        end: Where it arrives, (x_ft, y_ft).
        speed_ft_per_frame: Travel speed, feet per frame (> 0).

    Returns:
        The release frame, in [hold_end, arrival].
    """
    flight_frames = math.ceil(distance_ft(start, end) / speed_ft_per_frame)
    return min(max(hold_end, arrival - flight_frames), arrival)


def _flight(
    history: _TrackHistory,
    track_id: int,
    hold_end: int,
    arrival: int,
    end: CourtPoint,
    speed_ft_per_frame: float,
    frame_index: int,
) -> BallPathPoint:
    """Ball position at frame_index while it is still held then flies to ``end`` by ``arrival``."""
    start = track_position(history, track_id, hold_end)
    release = release_frame(hold_end, arrival, start, end, speed_ft_per_frame)
    if frame_index <= release:
        return HeldBy(track_id, track_position(history, track_id, frame_index))
    released_at = track_position(history, track_id, release)
    return InFlight(interpolate(released_at, end, (frame_index - release) / (arrival - release)))


def _after_hold(
    history: _TrackHistory,
    hold: Hold,
    following: Hold | None,
    shot: Shot | None,
    frame_index: int,
    settings: BallPathSettings,
) -> BallPathPoint:
    """Ball position at a frame after ``hold`` ends; NoBall when nothing links the gap."""
    if shot is not None and frame_index <= shot.end_frame:
        return _flight(
            history,
            hold.track_id,
            hold.last_frame,
            shot.end_frame,
            shot.to_ft,
            settings.shot_speed_ft_per_frame,
            frame_index,
        )
    if following is None or following.first_frame - hold.last_frame > settings.max_link_frames:
        return NoBall()
    if shot is not None:  # rebound: from the basket to the next holder
        receiver = track_position(history, following.track_id, following.first_frame)
        return InFlight(
            interpolate(shot.to_ft, receiver, (frame_index - shot.end_frame) / (following.first_frame - shot.end_frame))
        )
    if following.track_id == hold.track_id:
        return HeldBy(hold.track_id, track_position(history, hold.track_id, frame_index))
    receiver = track_position(history, following.track_id, following.first_frame)
    return _flight(
        history,
        hold.track_id,
        hold.last_frame,
        following.first_frame,
        receiver,
        settings.pass_speed_ft_per_frame,
        frame_index,
    )


def infer_ball_path(
    frames: Sequence[TrackedFrame], holds: Sequence[Hold], events: Sequence[Pass | Shot], settings: BallPathSettings
) -> list[BallPathPoint]:
    """Place the ball on every frame.

    During a hold the ball is with the holder. After a hold it stays with the
    holder until it must leave, then flies to the next holder (or, for a
    shot, to the basket and then to the rebounder). Frames before the first hold
    belong to the first holder (if in view and within ``max_link_frames``). Frames that no hold
    explains use the detection if there is one.

    Args:
        frames: All frames, frame indexes increasing.
        holds: Holds in frame order (see ``passes.find_holds``); their tracks appear in frames.
        events: Passes and shots (see ``passes.detect_events``); only shots change the path.
        settings: Animation speeds and the longest gap bridged.

    Returns:
        One point per frame, aligned with frames.
    """
    history = build_history(frames)
    shots = {event.start_frame: event for event in events if isinstance(event, Shot)}
    starts = [hold.first_frame for hold in holds]
    path: list[BallPathPoint] = []
    for frame in frames:
        hold_index = bisect.bisect_right(starts, frame.frame_index) - 1
        point: BallPathPoint = NoBall()
        if hold_index >= 0:
            hold = holds[hold_index]
            following = holds[hold_index + 1] if hold_index + 1 < len(holds) else None
            if frame.frame_index <= hold.last_frame:
                point = HeldBy(hold.track_id, track_position(history, hold.track_id, frame.frame_index))
            else:
                point = _after_hold(history, hold, following, shots.get(hold.last_frame), frame.frame_index, settings)
        first_hold = holds[0] if holds else None
        if (
            hold_index < 0
            and first_hold is not None
            and 0 < first_hold.first_frame - frame.frame_index <= settings.max_link_frames
            and history[first_hold.track_id][0][0] <= frame.frame_index
        ):
            # Before the first catch the ball was already with that player, if they were in view.
            point = HeldBy(first_hold.track_id, track_position(history, first_hold.track_id, frame.frame_index))
        if isinstance(point, NoBall):
            point = DetectedOnly(frame.detected_ball_ft) if frame.detected_ball_ft is not None else NoBall()
        path.append(point)
    return path

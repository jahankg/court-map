"""Run the whole clip: detect, map to the court, split teams, find passes, write outputs.

Stages per frame, starting at the landmark frame:
1. Detect players and the ball (two resolutions, merged with NMS).
2. Update the homography from camera motion, or hold the last good one.
3. Project each player's feet and the ball to court feet; keep people on court.
4. Assign teams from jersey color (centroids locked on the first frame).
5. Find who has the ball.
Then, over the whole clip: detect passes, draw the map, write the MP4 and CSV.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from court_map.annotate import LandmarkSet
from court_map.ball_path import (
    BallPathPoint,
    BallPathSettings,
    HeldBy,
    InFlight,
    NoBall,
    TrackedFrame,
    drop_ball_jumps,
    infer_ball_path,
)
from court_map.detect import DEFAULT_WEIGHTS, Box, Detection, DetectorModel, detect_multiscale
from court_map.geometry import (
    CollinearPoints,
    CourtPoints,
    FitFailed,
    FloatArray,
    HomographyFit,
    MismatchedCounts,
    PointsOnHorizon,
    TooFewPoints,
    fit_homography,
    foot_point,
    is_on_court,
    pixel_to_court,
)
from court_map.hidden import HiddenSettings, infer_hidden
from court_map.io import (
    CsvWriteFailed,
    CsvWritten,
    EventRow,
    FrameSizeChanged,
    ImageArray,
    NoFrames,
    PositionRow,
    RowLabel,
    VideoNotFound,
    VideoSource,
    VideoUnreadable,
    VideoWritten,
    WriterUnavailable,
    iter_frames,
    open_video,
    write_events_csv,
    write_positions_csv,
    write_video,
)
from court_map.jerseys import (
    JerseyNumber,
    NoNumberReader,
    NumberReader,
    join_unread_tracks,
    link_tracks_by_number,
    read_number,
    split_swapped_tracks,
    verified_numbers,
)
from court_map.passes import (
    BallNotDetected,
    CourtPlayer,
    CourtPoint,
    FramePossession,
    Owner,
    Pass,
    PassSettings,
    Shot,
    ball_owner,
    detect_events,
    find_holds,
    nearest_basket,
)
from court_map.player_tracks import (
    TrackSettings,
    assign_track_ids,
    bystander_tracks,
    keep_team_limit,
    smooth_positions,
    smooth_teams,
    track_lifetimes,
)
from court_map.render import RenderSettings, draw_court, draw_frame, draw_overlay, stack_frames
from court_map.teams import (
    AssignedTeam,
    FloorColor,
    IdenticalColors,
    JerseyColor,
    JerseyColorResult,
    NoFloorPixels,
    TeamCentroids,
    TooFewPlayers,
    assign_team,
    estimate_floor_color,
    fit_team_centroids,
    jersey_color,
)
from court_map.tracking import Held, KeyFrame, TrackingSettings, feature_mask, floor_mask, step

OUTPUT_VIDEO_NAME: str = "court_map.mp4"
OUTPUT_DEMO_NAME: str = "demo.mp4"
OUTPUT_CSV_NAME: str = "positions.csv"
OUTPUT_EVENTS_NAME: str = "events.csv"
# Floor points for the tracking jump check, as fractions of (width, height):
# the lower part of a broadcast frame is almost always floor.
NO_NUMBERS = NoNumberReader()  # default: no OCR

REFERENCE_FRACTIONS: tuple[tuple[float, float], ...] = tuple((x, y) for y in (0.6, 0.75, 0.9) for x in (0.2, 0.5, 0.8))


@dataclass(frozen=True)
class PipelineSettings:
    """Every tuning value for one run.

    Attributes:
        weights: YOLO weights path or model name.
        image_sizes: Detector input sizes, pixels.
        min_confidence: Detector confidence cutoff, [0, 1].
        ball_min_confidence: Higher cutoff for balls, which are easily confused with heads and hands, [0, 1].
        nms_iou: Duplicate threshold when merging resolutions, IoU.
        court_margin_ft: People this far outside the court still count (players
            step out of bounds), feet.
        ignore_regions: Fixed screen areas with no court information, such as
            the broadcast score bar, as (x1, y1, x2, y2) pixels. Excluded from
            camera tracking.
        floor_tolerance: Lab distance within which a jersey pixel counts as floor.
        team_max_distance: Lab distance beyond which a person gets no team.
        seed: Random seed for k-means.
        trail_frames: Ball positions kept in the drawn trail, frames.
        player_trail_frames: Positions kept in each player's movement trail, frames (45 = 1.5 s at 30 fps).
        pass_display_frames: How long a pass arrow stays on screen after the catch, frames.
        demo_width_px: Width of the demo video (clip on top, map below), pixels.
        player_tracks: Linking thresholds for team smoothing across frames.
        hoop_padding_ratio: How far around a hoop box a ball still counts as at the
            hoop, as a fraction of the box size.
        ball_path: Speeds for the inferred ball between detections.
        jersey_read_every_frames: Read jersey numbers on every Nth frame (OCR is slow), frames.
        jersey_min_confidence: Lowest OCR confidence accepted for a jersey number, [0, 1].
        hidden: Limits for placing players the detector missed.
        tracking: Camera-motion settings.
        passes: Possession and pass settings.
        render: Map drawing settings.
    """

    weights: str = DEFAULT_WEIGHTS
    image_sizes: tuple[int, ...] = (640, 1280)
    min_confidence: float = 0.25
    ball_min_confidence: float = 0.25
    nms_iou: float = 0.5
    court_margin_ft: float = 2.0
    ignore_regions: tuple[Box, ...] = ()
    floor_tolerance: float = 15.0
    team_max_distance: float = 40.0
    seed: int = 0
    trail_frames: int = 30
    player_trail_frames: int = 45
    pass_display_frames: int = 45
    demo_width_px: int = 1400
    player_tracks: TrackSettings = field(default_factory=TrackSettings)
    hoop_padding_ratio: float = 0.5
    ball_path: BallPathSettings = field(default_factory=BallPathSettings)
    hidden: HiddenSettings = field(default_factory=HiddenSettings)
    jersey_read_every_frames: int = 3
    jersey_min_confidence: float = 0.6
    tracking: TrackingSettings = field(default_factory=TrackingSettings)
    passes: PassSettings = field(default_factory=PassSettings)
    render: RenderSettings = field(default_factory=RenderSettings)


@dataclass(frozen=True)
class BallSeen:
    """The ball's court position this frame.

    Attributes:
        position_ft: (x_ft, y_ft).
        box_px: The detected ball box in the frame, (x1, y1, x2, y2) pixels.
    """

    position_ft: CourtPoint
    box_px: Box


@dataclass(frozen=True)
class BallOffCourt:
    """Ball candidates were found, but none projects onto the court (fans' heads, a shot in the air).

    Attributes:
        candidate_count: How many ball candidates were rejected.
    """

    candidate_count: int


type BallState = BallSeen | BallNotDetected | BallOffCourt


@dataclass(frozen=True)
class FrameState:
    """Everything the map needs for one frame.

    Attributes:
        frame_index: 0-based frame number.
        players: People on court with their teams.
        player_boxes: Each player's box in the frame, pixels, in the same order as players.
        ball: Where the ball is, or that it was not found.
        possession: Who has the ball, or why nobody does.
        homography_held: True if this frame reused an older homography.
        ball_at_hoop: True if a ball was detected at a hoop (a shot reaching the rim).
        track_ids: Each player's track id, same order as players; filled in by ``postprocess``.
        ball_path: Where the map draws the ball, detected or inferred; filled in by ``postprocess``.
        numbers: Jersey number per player (None when unknown), same order as players; empty when OCR is off.
            Raw per-frame reads at first, then each track's most common read once ``postprocess`` has run.
        hidden: Players the detector missed, placed by ``infer_hidden``; filled in by ``postprocess``. Drawn on the
            map but have no box in the frame.
    """

    frame_index: int
    players: tuple[CourtPlayer, ...]
    player_boxes: tuple[Box, ...]
    ball: BallState
    possession: FramePossession
    homography_held: bool
    ball_at_hoop: bool = False
    track_ids: tuple[int, ...] = ()
    ball_path: BallPathPoint = field(default_factory=NoBall)
    numbers: tuple[int | None, ...] = ()
    hidden: tuple[CourtPlayer, ...] = ()


@dataclass(frozen=True)
class PipelineDone:
    """The run finished and wrote its outputs.

    Attributes:
        video_path: The map MP4.
        demo_path: The demo MP4: the clip with detection boxes, the map below.
        csv_path: The positions CSV.
        events_path: The passes-and-shots CSV.
        frame_count: Frames processed.
        held_frames: Frames that reused an older homography.
        ball_frames: Frames where the ball was detected.
        drawn_ball_frames: Frames where the map shows the ball, detected or inferred.
        pass_count: Passes detected.
        shot_count: Shots detected.
    """

    video_path: Path
    demo_path: Path
    csv_path: Path
    events_path: Path
    frame_count: int
    held_frames: int
    ball_frames: int
    drawn_ball_frames: int
    pass_count: int
    shot_count: int


@dataclass(frozen=True)
class LandmarkFrameMissing:
    """The video ended before the landmark frame.

    Attributes:
        frame_index: The landmark frame.
    """

    frame_index: int


@dataclass(frozen=True)
class NoPlayersOnFirstFrame:
    """No people were detected on court on the first frame, so teams cannot be fit."""


type PipelineFailure = (
    VideoNotFound
    | VideoUnreadable
    | TooFewPoints
    | MismatchedCounts
    | CollinearPoints
    | FitFailed
    | LandmarkFrameMissing
    | NoPlayersOnFirstFrame
    | NoFloorPixels
    | TooFewPlayers
    | IdenticalColors
    | NoFrames
    | WriterUnavailable
    | FrameSizeChanged
    | CsvWriteFailed
)
type PipelineResult = PipelineDone | PipelineFailure


def reference_pixels(width_px: int, height_px: int) -> FloatArray:
    """Return the fixed floor points used for the tracking jump check.

    Args:
        width_px: Frame width, pixels.
        height_px: Frame height, pixels.

    Returns:
        Points, shape (9, 2), pixels.
    """
    return np.array([(x * width_px, y * height_px) for x, y in REFERENCE_FRACTIONS], dtype=np.float64)


def ball_floor_pixel(ball_box: Box, player_boxes: Sequence[Box]) -> tuple[float, float]:
    """Return the image point on the floor below the ball.

    A held ball is at waist height, so its own pixel projects to the floor far
    behind the holder. When the ball's center is inside a player's box, use
    that player's foot line instead; otherwise use the ball's own bottom.

    Args:
        ball_box: Ball (x1, y1, x2, y2), pixels.
        player_boxes: Player boxes, pixels.

    Returns:
        (x_px, y_px) on the floor.
    """
    center_x, center_y = (ball_box[0] + ball_box[2]) / 2, (ball_box[1] + ball_box[3]) / 2
    for x1, y1, x2, y2 in player_boxes:
        if x1 <= center_x <= x2 and y1 <= center_y <= y2:
            return center_x, y2
    return foot_point(ball_box)


def project_point(homography: FloatArray, pixel: tuple[float, float]) -> CourtPoint | PointsOnHorizon:
    """Project one floor pixel to court feet.

    Args:
        homography: Pixel-to-court homography.
        pixel: (x_px, y_px).

    Returns:
        (x_ft, y_ft), or PointsOnHorizon if the pixel lies on the horizon.
    """
    match pixel_to_court(homography, np.array([pixel])):
        case CourtPoints(points=points):
            return float(points[0, 0]), float(points[0, 1])
        case PointsOnHorizon() as failure:
            return failure


def locate_ball(
    homography: FloatArray, detections: Sequence[Detection], player_boxes: Sequence[Box], margin_ft: float
) -> BallState:
    """Place the most confident ball candidate that projects onto the court.

    Args:
        homography: Pixel-to-court homography.
        detections: One frame's detections (non-ball ones are ignored).
        player_boxes: On-court player boxes, used to drop a held ball to the holder's feet.
        margin_ft: Allowed distance outside the court, feet.

    Returns:
        BallSeen at the floor position; BallNotDetected if there are no ball
        candidates; BallOffCourt if every candidate lands off the court or on the horizon.
    """
    balls = sorted((d for d in detections if d.label == "ball"), key=lambda d: d.confidence, reverse=True)
    if not balls:
        return BallNotDetected()
    for ball in balls:
        position = project_point(homography, ball_floor_pixel(ball.box, player_boxes))
        if not isinstance(position, PointsOnHorizon) and is_on_court(*position, margin_ft):
            return BallSeen(position, ball.box)
    return BallOffCourt(len(balls))


def players_on_court(
    homography: FloatArray, player_detections: Sequence[Detection], margin_ft: float
) -> list[tuple[Detection, CourtPoint]]:
    """Project player feet to the court and keep those on it.

    Drops fans, bench and people the homography puts on the horizon.

    Args:
        homography: Pixel-to-court homography.
        player_detections: This frame's player detections.
        margin_ft: Allowed distance outside the court, feet.

    Returns:
        (detection, (x_ft, y_ft)) pairs for people on court.
    """
    kept: list[tuple[Detection, CourtPoint]] = []
    for detection in player_detections:
        position = project_point(homography, foot_point(detection.box))
        if not isinstance(position, PointsOnHorizon) and is_on_court(*position, margin_ft):
            kept.append((detection, position))
    return kept


def crop(frame: ImageArray, box: Box) -> ImageArray:
    """Cut a box out of a frame, clipped to the frame edges.

    Args:
        frame: BGR frame.
        box: (x1, y1, x2, y2), pixels.

    Returns:
        The crop; empty if the box lies outside the frame.
    """
    height, width = frame.shape[:2]
    x1, y1 = max(int(box[0]), 0), max(int(box[1]), 0)
    x2, y2 = min(int(box[2]), width), min(int(box[3]), height)
    return frame[y1 : max(y2, y1), x1 : max(x2, x1)]


def jersey_colors(
    frame: ImageArray, detections: Sequence[Detection], floor_lab: FloatArray, tolerance: float
) -> list[JerseyColorResult]:
    """Measure each person's jersey color.

    Args:
        frame: BGR frame.
        detections: People to measure.
        floor_lab: Floor color, Lab units.
        tolerance: Floor-match tolerance, Lab units.

    Returns:
        One result per detection, in order (see ``teams.jersey_color``).
    """
    return [jersey_color(crop(frame, detection.box), floor_lab, tolerance) for detection in detections]


def court_players(
    positions: Sequence[CourtPoint],
    colors: Sequence[JerseyColorResult],
    centroids: TeamCentroids,
    max_distance: float,
) -> tuple[CourtPlayer, ...]:
    """Combine court positions and jersey colors into players with teams.

    Args:
        positions: (x_ft, y_ft) per person.
        colors: Jersey color result per person.
        centroids: Locked team colors.
        max_distance: Lab distance beyond which a person gets no team.

    Returns:
        One CourtPlayer per person; team None when unknown.
    """
    players = []
    for position, color in zip(positions, colors, strict=True):
        team = None
        if isinstance(color, JerseyColor):
            assignment = assign_team(color.lab, centroids, max_distance)
            team = assignment.team if isinstance(assignment, AssignedTeam) else None
        players.append(CourtPlayer(position, team))
    return tuple(players)


def owner_flags(state: FrameState) -> list[bool]:
    """Return, per player, whether they own the ball this frame.

    Args:
        state: One frame.

    Returns:
        One flag per player in ``state.players``.
    """
    owner = state.possession.owner
    owner_index = owner.player_index if isinstance(owner, Owner) else -1
    return [index == owner_index for index in range(len(state.players))]


def position_rows(state: FrameState) -> list[PositionRow]:
    """Build the CSV rows for one frame.

    Args:
        state: One frame.

    Returns:
        One row per player, one per hidden player ("player_inferred"), then one for the ball when the map shows it:
        "ball" when detected with no holder, "ball_held" when placed on its
        holder, "ball_in_flight" when interpolated along a pass or shot.
    """
    rows = [
        PositionRow(state.frame_index, "player", p.position_ft[0], p.position_ft[1], p.team, is_owner)
        for p, is_owner in zip(state.players, owner_flags(state), strict=True)
    ]
    rows += [
        PositionRow(state.frame_index, "player_inferred", p.position_ft[0], p.position_ft[1], p.team, False)
        for p in state.hidden
    ]
    point = state.ball_path
    if not isinstance(point, NoBall):
        label: RowLabel = (
            "ball_held" if isinstance(point, HeldBy) else "ball_in_flight" if isinstance(point, InFlight) else "ball"
        )
        rows.append(PositionRow(state.frame_index, label, point.position_ft[0], point.position_ft[1], None, False))
    return rows


def ball_trail(states: Sequence[FrameState], index: int, trail_frames: int) -> list[CourtPoint]:
    """Return the ball positions to draw for one frame, oldest first.

    Args:
        states: All frames, in order.
        index: Position of the current frame in ``states``.
        trail_frames: How many frames back to look.

    Returns:
        Ball path positions (detected or inferred). Empty when the current
        frame has no ball, so a stale ball is never drawn.
    """
    if isinstance(states[index].ball_path, NoBall):
        return []
    window = states[max(index - trail_frames + 1, 0) : index + 1]
    return [s.ball_path.position_ft for s in window if not isinstance(s.ball_path, NoBall)]


def event_row(event: Pass | Shot) -> EventRow:
    """Describe a pass or shot as a CSV row.

    Args:
        event: The pass or shot.

    Returns:
        The row, with kind "pass" or "shot".
    """
    kind: Literal["pass", "shot"] = "pass" if isinstance(event, Pass) else "shot"
    return EventRow(kind, event.team, event.start_frame, event.end_frame, event.from_ft, event.to_ft)


def player_trails(states: Sequence[FrameState], index: int, trail_frames: int) -> list[list[CourtPoint]]:
    """Return each player's recent path in one frame, oldest first.

    Args:
        states: All frames, in order.
        index: Position of the current frame in ``states``.
        trail_frames: How many frames back to look.

    Returns:
        One list per player of the current frame (same order): that player's track positions over the window,
        ending at the current position. A single point for a player first seen in this frame; empty lists when
        the frames have no track ids.
    """
    if len(states[index].track_ids) != len(states[index].players):  # not tracked (postprocess not run)
        return [[] for _ in states[index].players]
    window = states[max(index - trail_frames + 1, 0) : index + 1]
    paths: dict[int, list[CourtPoint]] = {}
    for state in window:
        for track_id, player in zip(state.track_ids, state.players, strict=True):
            paths.setdefault(track_id, []).append(player.position_ft)
    return [paths[track_id] for track_id in states[index].track_ids]


def visible_passes(passes: Sequence[Pass | Shot], frame_index: int, display_frames: int) -> list[Pass | Shot]:
    """Return the passes and shots to draw on one frame.

    Args:
        passes: All passes and shots in the clip.
        frame_index: The frame being drawn.
        display_frames: How long an arrow stays after the catch (or the ball reaching the hoop), frames.

    Returns:
        Events that ended at or before this frame, within the display window.
    """
    return [p for p in passes if p.end_frame <= frame_index < p.end_frame + display_frames]


def render_frames(
    states: Sequence[FrameState], passes: Sequence[Pass | Shot], settings: PipelineSettings
) -> Iterator[ImageArray]:
    """Draw the map for every frame.

    Args:
        states: All frames, in order.
        passes: All passes.
        settings: Trail, pass and drawing settings.

    Yields:
        One map image per frame.
    """
    court = draw_court(settings.render)
    for index, state in enumerate(states):
        trail = ball_trail(states, index, settings.trail_frames)
        shown = visible_passes(passes, state.frame_index, settings.pass_display_frames)
        trails = player_trails(states, index, settings.player_trail_frames)
        yield draw_frame(court, state.players, trail, shown, settings.render, state.numbers, state.hidden, trails)


def postprocess(states: Sequence[FrameState], settings: PipelineSettings) -> tuple[list[FrameState], list[Pass | Shot]]:
    """Link players into tracks (re-joined by jersey number), steady their teams, find passes and shots, and place the ball on every frame.

    Args:
        states: All processed frames, in order.
        settings: Track, pass and ball-path settings.

    Returns:
        (states with track ids, smoothed teams, possession and ball path; passes and shots in frame order).
    """
    pieces = assign_track_ids(
        [(s.frame_index, [p.position_ft for p in s.players]) for s in states], settings.player_tracks
    )
    pieces = split_swapped_tracks(
        pieces, [s.numbers or (None,) * len(s.players) for s in states], [[p.team for p in s.players] for s in states]
    )
    track_ids = link_tracks_by_number(
        [s.frame_index for s in states],
        pieces,
        [s.numbers or (None,) * len(s.players) for s in states],
        [[p.team for p in s.players] for s in states],
    )
    track_ids = join_unread_tracks(
        [s.frame_index for s in states],
        track_ids,
        [[p.position_ft for p in s.players] for s in states],
        [s.numbers or (None,) * len(s.players) for s in states],
        [[p.team for p in s.players] for s in states],
    )
    number_of_track = verified_numbers(
        [s.frame_index for s in states],
        track_ids,
        [s.numbers or (None,) * len(s.players) for s in states],
        [[p.team for p in s.players] for s in states],
    )
    smoothed = smooth_teams([s.players for s in states], track_ids)
    smoothed = smooth_positions(smoothed, track_ids, settings.player_tracks.position_half_window_frames)
    # A ball at the rim is at the basket (its floor projection lands on whoever stands below), so it anchors
    # the jump check there and is never owned.
    seen = [
        (s.frame_index, nearest_basket(s.ball.position_ft) if s.ball_at_hoop else s.ball.position_ft)
        for s in states
        if isinstance(s.ball, BallSeen)
    ]
    rim_frames = {s.frame_index for s in states if s.ball_at_hoop}
    trusted = drop_ball_jumps(seen, settings.ball_path) - rim_frames
    owned = []
    for state, players, ids in zip(states, smoothed, track_ids, strict=True):
        if isinstance(state.ball, BallSeen) and state.frame_index in trusted:
            owner = ball_owner(state.ball.position_ft, players, settings.passes)
            if isinstance(owner, Owner):
                owned.append((state.frame_index, ids[owner.player_index], owner))
    holds = find_holds(owned, settings.passes)
    events = detect_events(holds, [s.frame_index for s in states if s.ball_at_hoop], settings.passes)
    tracked = [
        TrackedFrame(
            s.frame_index,
            {track_id: p.position_ft for track_id, p in zip(ids, players, strict=True)},
            s.ball.position_ft if isinstance(s.ball, BallSeen) and s.frame_index in trusted else None,
        )
        for s, players, ids in zip(states, smoothed, track_ids, strict=True)
    ]
    path = infer_ball_path(tracked, holds, events, settings.ball_path)
    # Extra people are dropped only now, so they cannot change the ball's story; the holder always stays.
    holder_tracks = [point.track_id if isinstance(point, HeldBy) else None for point in path]
    states, smoothed, track_ids = drop_extra_players(states, smoothed, track_ids, holder_tracks, settings.player_tracks)
    team_of = {
        track_id: player.team
        for players, ids in zip(smoothed, track_ids, strict=True)
        for player, track_id in zip(players, ids, strict=True)
        if player.team is not None
    }
    hidden = infer_hidden(
        [
            {track_id: player.position_ft for player, track_id in zip(players, ids, strict=True)}
            for players, ids in zip(smoothed, track_ids, strict=True)
        ],
        team_of,
        settings.hidden,
    )
    return [
        replace(
            state,
            players=players,
            track_ids=tuple(ids),
            ball_path=point,
            possession=FramePossession(state.frame_index, holder(point, players, ids)),
            numbers=tuple(number_of_track.get(track_id) for track_id in ids),
            hidden=tuple(CourtPlayer(h.position_ft, h.team) for h in hiding),
        )
        for state, players, ids, point, hiding in zip(states, smoothed, track_ids, path, hidden, strict=True)
    ], events


def drop_extra_players(
    states: Sequence[FrameState],
    players: Sequence[tuple[CourtPlayer, ...]],
    track_ids: Sequence[Sequence[int]],
    holder_tracks: Sequence[int | None],
    settings: TrackSettings,
) -> tuple[list[FrameState], list[tuple[CourtPlayer, ...]], list[list[int]]]:
    """Remove bystanders and players beyond the team limit from every frame (see ``bystander_tracks``, ``keep_team_limit``).

    Args:
        states: All frames, in order.
        players: Each frame's players with smoothed teams, aligned with states.
        track_ids: Each frame's track ids, aligned with players.
        holder_tracks: Each frame's ball holder's track id, never dropped; None when nobody holds it.
        settings: Holds the per-team limit.

    Returns:
        (states with the dropped players' boxes and numbers removed, the kept players, their track ids).
        Unchanged when no frame is over the limit.
    """
    lifetimes = track_lifetimes(track_ids)
    bystanders = bystander_tracks([[p.position_ft for p in frame] for frame in players], track_ids, settings)
    kept_states: list[FrameState] = []
    kept_players: list[tuple[CourtPlayer, ...]] = []
    kept_ids: list[list[int]] = []
    for state, frame_players, ids, holder_track in zip(states, players, track_ids, holder_tracks, strict=True):
        keep = keep_team_limit(
            [p.team for p in frame_players], ids, lifetimes, settings.max_players_per_team, holder_track
        )
        keep = [k and (t not in bystanders or t == holder_track) for k, t in zip(keep, ids, strict=True)]
        kept_states.append(
            replace(
                state,
                player_boxes=tuple(b for b, k in zip(state.player_boxes, keep, strict=True) if k),
                numbers=tuple(n for n, k in zip(state.numbers, keep, strict=True) if k) if state.numbers else (),
            )
        )
        kept_players.append(tuple(p for p, k in zip(frame_players, keep, strict=True) if k))
        kept_ids.append([t for t, k in zip(ids, keep, strict=True) if k])
    return kept_states, kept_players, kept_ids


def holder(point: BallPathPoint, players: Sequence[CourtPlayer], track_ids: Sequence[int]) -> Owner | BallNotDetected:
    """Return the player who has the ball according to the ball path.

    Args:
        point: This frame's ball path point.
        players: This frame's players.
        track_ids: Their track ids, same order.

    Returns:
        Owner for the holder (distance 0: the ball is drawn on them), or
        BallNotDetected when the ball is loose, in flight, unknown, or its holder is not seen this frame.
    """
    if isinstance(point, HeldBy) and point.track_id in track_ids:
        index = list(track_ids).index(point.track_id)
        return Owner(index, players[index].position_ft, players[index].team, 0.0)
    return BallNotDetected()


def ball_near_hoop(detections: Sequence[Detection], padding_ratio: float) -> bool:
    """Decide whether any detected ball is at a detected hoop.

    Uses pixel boxes directly: a ball at the rim is in the air, so its floor
    projection is meaningless.

    Args:
        detections: One frame's detections.
        padding_ratio: Grow each hoop box by this fraction of its width and height on every side.

    Returns:
        True if a ball's center lies inside a padded hoop box.
    """
    balls = [d.box for d in detections if d.label == "ball"]
    for x1, y1, x2, y2 in (d.box for d in detections if d.label == "hoop"):
        pad_x, pad_y = (x2 - x1) * padding_ratio, (y2 - y1) * padding_ratio
        for bx1, by1, bx2, by2 in balls:
            center_x, center_y = (bx1 + bx2) / 2, (by1 + by2) / 2
            if x1 - pad_x <= center_x <= x2 + pad_x and y1 - pad_y <= center_y <= y2 + pad_y:
                return True
    return False


def demo_frames(
    clip_frames: Iterator[ImageArray],
    states: Sequence[FrameState],
    map_frames: Iterator[ImageArray],
    settings: PipelineSettings,
) -> Iterator[ImageArray]:
    """Draw detection boxes on each clip frame and stack the map below it.

    Args:
        clip_frames: The clip's frames, starting at states[0].frame_index.
        states: All processed frames, in order.
        map_frames: One map image per state, in order.
        settings: Colors and demo width.

    Yields:
        One demo image per state; stops at the shortest input.
    """
    for frame, state, court_map in zip(clip_frames, states, map_frames, strict=False):
        ball_boxes = [state.ball.box_px] if isinstance(state.ball, BallSeen) else []
        overlay = draw_overlay(frame, state.players, state.player_boxes, ball_boxes, settings.render, state.numbers)
        yield stack_frames(overlay, court_map, settings.demo_width_px)


@dataclass(frozen=True)
class _TeamSetup:
    """Values fixed on the first frame."""

    floor_lab: FloatArray
    centroids: TeamCentroids


def _setup_teams(
    frame: ImageArray, people: Sequence[Detection], settings: PipelineSettings
) -> _TeamSetup | NoPlayersOnFirstFrame | NoFloorPixels | TooFewPlayers | IdenticalColors:
    """Estimate the floor color and lock the team centroids on the first frame.

    Args:
        frame: The first frame.
        people: People on court in it.
        settings: Floor tolerance and seed.

    Returns:
        The locked floor color and centroids, or why they could not be fit.
    """
    if not people:
        return NoPlayersOnFirstFrame()
    boxes = [(int(x1), int(y1), int(x2), int(y2)) for x1, y1, x2, y2 in (p.box for p in people)]
    floor = estimate_floor_color(frame, boxes)
    if not isinstance(floor, FloorColor):
        return floor
    floor_lab = floor.lab
    results = jersey_colors(frame, people, floor_lab, settings.floor_tolerance)
    colors = [r.lab for r in results if isinstance(r, JerseyColor)]
    centroids = fit_team_centroids(np.array(colors, dtype=np.float64).reshape(-1, 3), settings.seed)
    if not isinstance(centroids, TeamCentroids):
        return centroids
    return _TeamSetup(floor_lab, centroids)


def process_frames(
    frames: Iterator[ImageArray],
    detector: DetectorModel,
    landmarks: LandmarkSet,
    homography: FloatArray,
    device: str,
    settings: PipelineSettings,
    number_reader: NumberReader = NO_NUMBERS,
) -> list[FrameState] | LandmarkFrameMissing | NoPlayersOnFirstFrame | NoFloorPixels | TooFewPlayers | IdenticalColors:
    """Run detection, tracking, projection, teams and possession over every frame.

    Args:
        frames: The clip's frames from frame 0.
        detector: Player and ball detector.
        landmarks: Clicked landmarks; tracking starts at their frame.
        homography: Homography fitted to the landmarks.
        device: Torch device for the detector.
        settings: All tuning values.
        number_reader: Jersey-number OCR; the default reads nothing.

    Returns:
        One FrameState per frame from the landmark frame on, or why the run stopped.
    """
    states: list[FrameState] = []
    keyframe: KeyFrame | None = None
    teams: _TeamSetup | None = None
    for frame_index, frame in enumerate(frames):
        if frame_index < landmarks.frame_index:
            continue
        detections = detect_multiscale(
            detector, frame, frame_index, settings.image_sizes, settings.min_confidence, settings.nms_iou, device
        )
        detections = [d for d in detections if d.label != "ball" or d.confidence >= settings.ball_min_confidence]
        moving_boxes = [d.box for d in detections if d.label in ("player", "referee")]
        gray = np.asarray(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
        blocked = [*moving_boxes, *settings.ignore_regions]
        known = keyframe.homography if keyframe is not None else homography
        mask = feature_mask(gray.shape[:2], blocked, settings.tracking.player_padding_px) & floor_mask(
            gray.shape[:2], known, settings.tracking.floor_margin_ft
        )
        held = False
        if keyframe is None:
            keyframe = KeyFrame(frame_index, gray, mask, homography)
        else:
            references = reference_pixels(frame.shape[1], frame.shape[0])
            keyframe, result = step(keyframe, frame_index, gray, mask, references, settings.tracking)
            held = isinstance(result, Held)
            homography = result.homography
        on_court = players_on_court(
            homography, [d for d in detections if d.label == "player"], settings.court_margin_ft
        )
        people = [detection for detection, _ in on_court]
        if teams is None:
            setup = _setup_teams(frame, people, settings)
            if not isinstance(setup, _TeamSetup):
                return setup
            teams = setup
        colors = jersey_colors(frame, people, teams.floor_lab, settings.floor_tolerance)
        players = court_players([p for _, p in on_court], colors, teams.centroids, settings.team_max_distance)
        ball = locate_ball(homography, detections, [d.box for d in people], settings.court_margin_ft)
        possession = FramePossession(
            frame_index,
            ball_owner(ball.position_ft, players, settings.passes) if isinstance(ball, BallSeen) else BallNotDetected(),
        )
        at_hoop = ball_near_hoop(detections, settings.hoop_padding_ratio)
        read = (frame_index - landmarks.frame_index) % settings.jersey_read_every_frames == 0
        readings = [
            read_number(number_reader, frame, p.box, settings.jersey_min_confidence) if read else None for p in people
        ]
        numbers = tuple(r.number if isinstance(r, JerseyNumber) else None for r in readings)
        states.append(
            FrameState(
                frame_index, players, tuple(d.box for d in people), ball, possession, held, at_hoop, numbers=numbers
            )
        )
    if keyframe is None:
        return LandmarkFrameMissing(landmarks.frame_index)
    return states


def run(
    video_path: Path,
    landmarks: LandmarkSet,
    output_dir: Path,
    detector: DetectorModel,
    device: str,
    settings: PipelineSettings,
    number_reader: NumberReader = NO_NUMBERS,
) -> PipelineResult:
    """Process a clip end to end and write the map MP4, the demo MP4 and the positions CSV.

    Args:
        video_path: The broadcast clip.
        landmarks: Landmarks clicked on one of its frames.
        output_dir: Folder for outputs; created if missing.
        detector: Player and ball detector (``YoloDetector`` normally).
        device: Torch device for the detector.
        settings: All tuning values.
        number_reader: Jersey-number OCR; the default reads nothing.

    Returns:
        PipelineDone with output paths and counts, or the first failure.
    """
    source = open_video(video_path)
    if not isinstance(source, VideoSource):
        return source
    fit = fit_homography(landmarks.pixel_array(), landmarks.court_array())
    if not isinstance(fit, HomographyFit):
        return fit
    processed = process_frames(iter_frames(source), detector, landmarks, fit.matrix, device, settings, number_reader)
    if not isinstance(processed, list):
        return processed
    states, passes = postprocess(processed, settings)
    output_dir.mkdir(parents=True, exist_ok=True)
    video_out = output_dir / OUTPUT_VIDEO_NAME
    written = write_video(video_out, render_frames(states, passes, settings), source.fps)
    if not isinstance(written, VideoWritten):
        return written
    replay = open_video(video_path)
    if not isinstance(replay, VideoSource):
        return replay
    clip_frames = itertools.islice(iter_frames(replay), states[0].frame_index, None)
    demo_out = output_dir / OUTPUT_DEMO_NAME
    demo = write_video(
        demo_out, demo_frames(clip_frames, states, render_frames(states, passes, settings), settings), source.fps
    )
    if not isinstance(demo, VideoWritten):
        return demo
    rows = [row for state in states for row in position_rows(state)]
    csv_result = write_positions_csv(output_dir / OUTPUT_CSV_NAME, rows)
    if not isinstance(csv_result, CsvWritten):
        return csv_result
    events_result = write_events_csv(output_dir / OUTPUT_EVENTS_NAME, [event_row(event) for event in passes])
    if not isinstance(events_result, CsvWritten):
        return events_result
    return PipelineDone(
        video_path=video_out,
        demo_path=demo_out,
        csv_path=csv_result.path,
        events_path=events_result.path,
        frame_count=len(states),
        held_frames=sum(s.homography_held for s in states),
        ball_frames=sum(isinstance(s.ball, BallSeen) for s in states),
        drawn_ball_frames=sum(not isinstance(s.ball_path, NoBall) for s in states),
        pass_count=sum(isinstance(e, Pass) for e in passes),
        shot_count=sum(isinstance(e, Shot) for e in passes),
    )

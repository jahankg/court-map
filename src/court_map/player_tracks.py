"""Link players across frames and give each one a steady team.

Team colors are measured fresh every frame, and a box that overlaps another
player picks up the wrong jersey. Linking each player's court positions into
a track lets the team be decided by a majority vote over the whole track.

Matching is greedy nearest-neighbour in court feet, so it is unaffected by
camera motion. Positions are (x_ft, y_ft); gaps are counted in frames.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace

from court_map.geometry import is_on_court
from court_map.passes import CourtPlayer, CourtPoint, distance_ft
from court_map.teams import Team


@dataclass(frozen=True)
class TrackSettings:
    """Thresholds for linking players across frames.

    Attributes:
        max_gap_frames: A track missing for longer than this ends, frames (15 = 0.5 s at 30 fps).
        max_speed_ft_per_frame: Fastest a player moves, feet per frame (1.0 = 30 ft/s at 30 fps).
        match_slack_ft: Extra distance allowed for detection jitter, feet.
        max_players_per_team: Most players of one team shown in a frame (5 on court in basketball).
        position_half_window_frames: Each position is averaged with the same track's positions this many
            frames either side, frames (3 = 0.1 s at 30 fps); 0 turns smoothing off.
        min_shown_track_frames: A track seen in fewer frames than this is a flicker, not a player, frames.
        max_outside_fraction: A track outside the court lines in more than this share of its frames is a
            bystander (sideline staff, a fan at the baseline).
    """

    max_gap_frames: int = 15
    max_speed_ft_per_frame: float = 1.0
    match_slack_ft: float = 3.0
    max_players_per_team: int = 5
    position_half_window_frames: int = 3
    min_shown_track_frames: int = 5
    max_outside_fraction: float = 0.5


@dataclass
class _Track:
    """A track's last known position (mutable working state of ``assign_track_ids``)."""

    position_ft: CourtPoint
    frame_index: int


def assign_track_ids(frames: Sequence[tuple[int, Sequence[CourtPoint]]], settings: TrackSettings) -> list[list[int]]:
    """Give every player in every frame a track id.

    Each frame, the closest (player, live track) pairs are matched first; a
    pair matches if the player is within ``match_slack_ft`` plus the distance
    a player could run since the track was last seen. Unmatched players start
    new tracks.

    Args:
        frames: (frame_index, player positions) per frame, frame indexes increasing.
        settings: Linking thresholds.

    Returns:
        One list of track ids per frame, aligned with that frame's positions.
        Ids count up from 0 in order of first appearance.
    """
    tracks: dict[int, _Track] = {}
    all_ids: list[list[int]] = []
    for frame_index, positions in frames:
        candidates = []
        for track_id, track in tracks.items():
            gap = frame_index - track.frame_index
            if gap > settings.max_gap_frames:
                continue
            reach_ft = settings.match_slack_ft + settings.max_speed_ft_per_frame * gap
            for player_index, position in enumerate(positions):
                gap_ft = distance_ft(position, track.position_ft)
                if gap_ft <= reach_ft:
                    candidates.append((gap_ft, player_index, track_id))
        ids: list[int | None] = [None] * len(positions)
        used_tracks: set[int] = set()
        for _, player_index, track_id in sorted(candidates):
            if ids[player_index] is None and track_id not in used_tracks:
                ids[player_index] = track_id
                used_tracks.add(track_id)
        frame_ids = []
        for matched, position in zip(ids, positions, strict=True):
            new_id = len(tracks) if matched is None else matched
            tracks[new_id] = _Track(position, frame_index)
            frame_ids.append(new_id)
        all_ids.append(frame_ids)
    return all_ids


def majority_vote[T](track_ids: Sequence[Sequence[int]], values: Sequence[Sequence[T | None]]) -> dict[int, T]:
    """Find each track's most common value (team, jersey number).

    Args:
        track_ids: Track id per player per frame.
        values: Measured value per player per frame, aligned with track_ids; None votes are ignored.

    Returns:
        Track id -> winning value, for tracks with a clear winner. Tracks with
        no votes or a tied vote are left out.
    """
    votes: dict[int, Counter[T]] = {}
    for frame_ids, frame_values in zip(track_ids, values, strict=True):
        for track_id, value in zip(frame_ids, frame_values, strict=True):
            if value is not None:
                votes.setdefault(track_id, Counter())[value] += 1
    winners: dict[int, T] = {}
    for track_id, counter in votes.items():
        ranked = counter.most_common()
        if len(ranked) == 1 or ranked[0][1] > ranked[1][1]:
            winners[track_id] = ranked[0][0]
    return winners


def smooth_teams(
    frames: Sequence[Sequence[CourtPlayer]], track_ids: Sequence[Sequence[int]]
) -> list[tuple[CourtPlayer, ...]]:
    """Replace each player's per-frame team with their track's majority team.

    Args:
        frames: The players of each frame, in frame order.
        track_ids: Track id per player per frame (see ``assign_track_ids``), aligned with frames.

    Returns:
        The players of each frame, in order, with smoothed teams. A player
        whose track has no clear winner keeps the team measured in that frame.
    """
    measured: list[list[Team | None]] = [[p.team for p in players] for players in frames]
    winners: dict[int, Team] = majority_vote(track_ids, measured)
    return [
        tuple(
            replace(player, team=winners.get(track_id, player.team))
            for player, track_id in zip(players, ids, strict=True)
        )
        for players, ids in zip(frames, track_ids, strict=True)
    ]


def track_lifetimes(track_ids: Sequence[Sequence[int]]) -> Counter[int]:
    """Count the frames each track appears in.

    Args:
        track_ids: Track id per player per frame.

    Returns:
        Track id -> frame count. Empty for no frames.
    """
    return Counter(track_id for ids in track_ids for track_id in ids)


def bystander_tracks(
    positions: Sequence[Sequence[CourtPoint]], track_ids: Sequence[Sequence[int]], settings: TrackSettings
) -> set[int]:
    """Find the tracks that are flickers or people standing outside the court.

    Args:
        positions: Each player's court position per frame, feet.
        track_ids: Track id per player per frame, aligned with positions.
        settings: Uses ``min_shown_track_frames`` and ``max_outside_fraction``.

    Returns:
        Track ids to leave off the map; empty when every track is a player.
    """
    lifetimes = track_lifetimes(track_ids)
    outside: Counter[int] = Counter(
        track_id
        for frame_positions, ids in zip(positions, track_ids, strict=True)
        for (x_ft, y_ft), track_id in zip(frame_positions, ids, strict=True)
        if not is_on_court(x_ft, y_ft)
    )
    return {
        track_id
        for track_id, frames in lifetimes.items()
        if frames < settings.min_shown_track_frames or outside[track_id] > settings.max_outside_fraction * frames
    }


def keep_team_limit(
    teams: Sequence[Team | None],
    track_ids: Sequence[int],
    lifetimes: Counter[int],
    max_per_team: int,
    protected_track: int | None,
) -> list[bool]:
    """Choose which of a frame's players to keep so no team has more than max_per_team.

    Extra people are track fragments, duplicate boxes or people at the court
    edge; they have short tracks. So each team keeps its longest-lived tracks
    (ties: earlier players, which are the more confident detections), and
    always the protected track.

    Args:
        teams: Each player's team, None when unknown (never dropped).
        track_ids: Each player's track id, same order.
        lifetimes: Frames per track (see ``track_lifetimes``).
        max_per_team: Most players kept per team (>= 1).
        protected_track: A track kept whatever its length (the ball holder); None for none.

    Returns:
        One flag per player, True to keep. All True when no team is over the limit.
    """
    keep = [True] * len(teams)
    for team in {team for team in teams if team is not None}:
        members = [i for i, t in enumerate(teams) if t == team]
        ranked = sorted(members, key=lambda i: (track_ids[i] != protected_track, -lifetimes[track_ids[i]], i))
        for index in ranked[max_per_team:]:
            keep[index] = False
    return keep


def smooth_positions(
    frames: Sequence[Sequence[CourtPlayer]], track_ids: Sequence[Sequence[int]], half_window_frames: int
) -> list[tuple[CourtPlayer, ...]]:
    """Steady each player's position by averaging it along their track.

    Detection boxes jitter by a foot or so from frame to frame. Averaging a
    track's positions over a short window removes that without lagging, since
    the window is centered. Near a track's ends the window holds fewer frames.

    Args:
        frames: The players of each frame, in frame order.
        track_ids: Track id per player per frame (see ``assign_track_ids``), aligned with frames.
        half_window_frames: Frames either side included in the average (>= 0); 0 changes nothing.

    Returns:
        The players of each frame, in order, with smoothed positions and the same teams.
    """
    by_track: dict[int, dict[int, CourtPoint]] = {}
    for frame_index, (players, ids) in enumerate(zip(frames, track_ids, strict=True)):
        for player, track_id in zip(players, ids, strict=True):
            by_track.setdefault(track_id, {})[frame_index] = player.position_ft

    def average(track_id: int, frame_index: int) -> CourtPoint:
        samples = [
            by_track[track_id][i]
            for i in range(frame_index - half_window_frames, frame_index + half_window_frames + 1)
            if i in by_track[track_id]
        ]
        return (sum(x for x, _ in samples) / len(samples), sum(y for _, y in samples) / len(samples))

    return [
        tuple(
            replace(player, position_ft=average(track_id, frame_index))
            for player, track_id in zip(players, ids, strict=True)
        )
        for frame_index, (players, ids) in enumerate(zip(frames, track_ids, strict=True))
    ]

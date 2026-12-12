"""Place players that the detector could not see, using the whole clip.

A player behind another one is missing from the detections, but the clip
shows where they went: a player who appears next to another player
a second in was probably standing behind them before, and a player who
vanishes and a same-team player who appears nearby a moment later are one
person. Basketball also fixes how many people exist: at most five per team
are on court, so nothing is placed once a team is full.

Positions are (x_ft, y_ft) court feet; times are indexes into the list of
frames (the clip is processed in frame order).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from court_map.passes import CourtPoint, distance_ft
from court_map.teams import Team

type FramePositions = dict[int, CourtPoint]
type Placer = Callable[[int, int, CourtPoint], bool]


@dataclass(frozen=True)
class HiddenSettings:
    """Limits for inferring hidden players.

    Attributes:
        max_team_size: Most players of one team on court (5 in basketball).
        occlusion_distance_ft: A player first or last seen within this distance of another was probably
            hidden by them, feet.
        max_fill_frames: Longest stretch filled for one player, frames (120 = 4 s at 30 fps).
        min_track_frames: Fewest frames a track must be seen in to be filled; shorter ones are
            fragments or false detections, frames (30 = 1 s at 30 fps).
        stitch_max_gap_frames: Longest gap between a track's end and a same-team track's start that
            still counts as one hidden player, frames (90 = 3 s at 30 fps).
        stitch_speed_ft_per_frame: Fastest a hidden player may have moved across a gap, feet per frame
            (0.25 = 7.5 ft/s at 30 fps: someone stuck behind another player is not sprinting).
        stitch_slack_ft: Extra distance allowed across a gap for detection jitter, feet.
    """

    max_team_size: int = 5
    occlusion_distance_ft: float = 5.0
    max_fill_frames: int = 120
    min_track_frames: int = 30
    stitch_max_gap_frames: int = 90
    stitch_speed_ft_per_frame: float = 0.25
    stitch_slack_ft: float = 3.0


@dataclass(frozen=True)
class HiddenPlayer:
    """A player placed without a detection.

    Attributes:
        track_id: The track this player continues (or begins).
        position_ft: (x_ft, y_ft).
        team: 0 or 1.
    """

    track_id: int
    position_ft: CourtPoint
    team: Team


def track_spans(frames: Sequence[FramePositions]) -> dict[int, tuple[int, int]]:
    """Find the first and last frame each track is seen in.

    Args:
        frames: Track id -> position, per frame.

    Returns:
        Track id -> (first index, last index). Empty for no frames.
    """
    spans: dict[int, tuple[int, int]] = {}
    for index, frame in enumerate(frames):
        for track_id in frame:
            first, _ = spans.get(track_id, (index, index))
            spans[track_id] = (first, index)
    return spans


def track_lifetimes_in(frames: Sequence[FramePositions]) -> Counter[int]:
    """Count the frames each track is seen in.

    Args:
        frames: Track id -> position, per frame.

    Returns:
        Track id -> frame count. Empty for no frames.
    """
    return Counter(track_id for frame in frames for track_id in frame)


def nearest_other(position: CourtPoint, frame: FramePositions, track_id: int, max_ft: float) -> int | None:
    """Return the track standing closest to a position, if within reach.

    Args:
        position: (x_ft, y_ft).
        frame: Track id -> position in one frame.
        track_id: This player's own track, never returned.
        max_ft: Farthest counted, feet.

    Returns:
        The nearest other track's id; None when none is within max_ft.
    """
    close = [
        (distance_ft(position, other_position), other)
        for other, other_position in frame.items()
        if other != track_id and distance_ft(position, other_position) <= max_ft
    ]
    return min(close)[1] if close else None


def _beside_someone(frame: FramePositions, track_id: int, settings: HiddenSettings) -> bool:
    """True if another player stands within occlusion_distance_ft of this track in the frame."""
    return nearest_other(frame[track_id], frame, track_id, settings.occlusion_distance_ft) is not None


def find_stitches(
    frames: Sequence[FramePositions], team_of: dict[int, Team], settings: HiddenSettings
) -> list[tuple[int, int]]:
    """Pair each track that ends beside another player with the same-team track that starts soon after beside one.

    A player hidden by someone is next to them when they vanish and when they reappear; a track
    that ends or starts in open court left the view, and is not paired.

    Args:
        frames: Track id -> position, per frame.
        team_of: Each track's team; tracks without one are never paired.
        settings: Gap, speed and slack limits.

    Returns:
        (earlier track, later track) pairs, each track in at most one pair; closest pairs win.
    """
    spans = track_spans(frames)
    seen = track_lifetimes_in(frames)
    candidates: list[tuple[float, int, int]] = []
    for earlier, (_, end) in spans.items():
        for later, (start, _) in spans.items():
            if min(seen[earlier], seen[later]) < settings.min_track_frames:
                continue
            gap = start - end
            if earlier == later or gap < 1 or gap > settings.stitch_max_gap_frames:
                continue
            if earlier not in team_of or team_of.get(later) != team_of[earlier]:
                continue
            if not (
                _beside_someone(frames[end], earlier, settings) and _beside_someone(frames[start], later, settings)
            ):
                continue
            gap_ft = distance_ft(frames[end][earlier], frames[start][later])
            if gap_ft <= settings.stitch_slack_ft + settings.stitch_speed_ft_per_frame * gap:
                candidates.append((gap_ft, earlier, later))
    pairs: list[tuple[int, int]] = []
    used_earlier: set[int] = set()
    used_later: set[int] = set()
    for _, earlier, later in sorted(candidates):
        if earlier not in used_earlier and later not in used_later:
            pairs.append((earlier, later))
            used_earlier.add(earlier)
            used_later.add(later)
    return pairs


def infer_hidden(
    frames: Sequence[FramePositions], team_of: dict[int, Team], settings: HiddenSettings
) -> list[list[HiddenPlayer]]:
    """Place the players that are missing from each frame.

    Gaps between two pieces of one player are filled by walking between the
    pieces. A player first seen beside another is placed behind them in the
    earlier frames, moving with them; one last seen beside another is placed
    behind them afterwards. Nothing is placed when the team is already full or the
    other player is not there. Long-lived tracks are placed first, so a short
    fragment cannot take a team's last slot.

    Args:
        frames: Track id -> position of each visible player, per frame.
        team_of: Each track's team; tracks without one are never placed.
        settings: Team size and fill limits.

    Returns:
        One list per frame of the players placed in it; all empty when nothing is missing.
    """
    placed: list[list[HiddenPlayer]] = [[] for _ in frames]
    counts = [Counter(team_of[t] for t in frame if t in team_of) for frame in frames]

    def place(index: int, track_id: int, position: CourtPoint) -> bool:
        """Add a hidden player to a frame; False (nothing added) when that team is full."""
        team = team_of[track_id]
        if counts[index][team] >= settings.max_team_size:
            return False
        counts[index][team] += 1
        placed[index].append(HiddenPlayer(track_id, position, team))
        return True

    spans = track_spans(frames)
    stitches = find_stitches(frames, team_of, settings)
    for earlier, later in stitches:
        (_, end), (start, _) = spans[earlier], spans[later]
        for index in range(end + 1, start):
            fraction = (index - end) / (start - end)
            a, b = frames[end][earlier], frames[start][later]
            place(index, earlier, (a[0] + (b[0] - a[0]) * fraction, a[1] + (b[1] - a[1]) * fraction))
    stitched_ends = {earlier for earlier, _ in stitches}
    stitched_starts = {later for _, later in stitches}
    seen = track_lifetimes_in(frames)
    for track_id, (first, last) in sorted(spans.items(), key=lambda item: -seen[item[0]]):
        if track_id not in team_of or seen[track_id] < settings.min_track_frames:
            continue
        if first > 0 and track_id not in stitched_starts:
            _fill_beside(frames, place, track_id, first, -1, settings)
        if last < len(frames) - 1 and track_id not in stitched_ends:
            _fill_beside(frames, place, track_id, last, 1, settings)
    return placed


def _fill_beside(
    frames: Sequence[FramePositions], place: Placer, track_id: int, at: int, step: int, settings: HiddenSettings
) -> None:
    """Walk away from frame ``at`` (step -1 earlier, +1 later), placing a player behind the one beside them there.

    Stops when that other player is not in a frame, the player is seen again, the team is full or
    max_fill_frames is reached.
    """
    anchor = frames[at][track_id]
    occluder = nearest_other(anchor, frames[at], track_id, settings.occlusion_distance_ft)
    if occluder is None:
        return
    offset = (anchor[0] - frames[at][occluder][0], anchor[1] - frames[at][occluder][1])
    index = at + step
    while 0 <= index < len(frames) and abs(index - at) <= settings.max_fill_frames:
        if occluder not in frames[index] or track_id in frames[index]:
            return
        base = frames[index][occluder]
        if not place(index, track_id, (base[0] + offset[0], base[1] + offset[1])):
            return
        index += step

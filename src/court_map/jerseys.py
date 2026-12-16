"""Read jersey numbers and use them to re-link player tracks.

Nearest-neighbour tracks break when a player is hidden for more than a few
frames, and the player comes back under a new track id. A jersey number read
on both pieces (same team, never on screen at the same time) shows they are
one player, so the pieces are joined.

OCR runs on the upper half of each player box (the chest number), upscaled,
with digits only. Numbers are 0-99. Frames are counted by frame index.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from court_map.detect import Box
from court_map.io import ImageArray
from court_map.passes import CourtPoint
from court_map.player_tracks import majority_vote
from court_map.teams import Team

TORSO_TOP_FRACTION = 1 / 8  # skip the head: box top to here is above the number
TORSO_BOTTOM_FRACTION = 1 / 2  # the number sits on the chest, above the waist
OCR_UPSCALE = 3  # numbers are ~20-30 px tall at 1080p; OCR reads them far better at 3x
MAX_JERSEY_NUMBER = 99
MIN_NUMBER_VOTES = 5  # reads a track needs for its top number to be shown
MIN_SWAP_RUN_FRAMES = 20  # a team run this long, with its own number, is a different player
MIN_SWAP_READS = 3  # reads of that run's number, and of the rest of the track's number
NUMBER_DOMINANCE = 1.25  # the top number needs this many times the votes of the runner-up
MAX_JOIN_GAP_FRAMES = 45  # an unread piece is joined to a numbered one at most this many frames apart (1.5 s at 30 fps)
MAX_JOIN_SPEED_FT_PER_FRAME = 0.5  # fastest a player runs between the two pieces (15 ft/s at 30 fps)
JOIN_SLACK_FT = 3.0  # extra distance allowed for projection jitter, feet
JOIN_AMBIGUITY_FT = 2.0  # two numbered players this close in how well they fit leave the piece unjoined


class NumberReader(Protocol):
    """Anything that reads digit strings from an image."""

    def read_digits(self, image: ImageArray) -> list[tuple[str, float]]:
        """Return (text, confidence in [0, 1]) for each digit string found."""
        ...


class NoNumberReader:
    """A reader that never finds a number: runs without OCR."""

    def read_digits(self, image: ImageArray) -> list[tuple[str, float]]:
        """Return no readings.

        Args:
            image: Ignored.

        Returns:
            An empty list.
        """
        return []


class EasyOcrReader:
    """EasyOCR restricted to digits, on the CPU.

    Loading downloads EasyOCR's detection and recognition models (~100 MB)
    on first use into ~/.EasyOCR.
    """

    def __init__(self) -> None:
        """Load the English model.

        Raises:
            Download or loading errors from EasyOCR propagate.
        """
        import easyocr  # type: ignore[import-untyped]  # slow import, only when OCR is wanted

        self._reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    def read_digits(self, image: ImageArray) -> list[tuple[str, float]]:
        """Read digit strings.

        Args:
            image: BGR image.

        Returns:
            (text, confidence) per string found.
        """
        return [
            (str(text), float(confidence))
            for _, text, confidence in self._reader.readtext(image, allowlist="0123456789")
        ]


@dataclass(frozen=True)
class JerseyNumber:
    """A number read from a jersey."""

    number: int


@dataclass(frozen=True)
class NoNumber:
    """No confident 1-2 digit reading.

    Attributes:
        readings: Everything the reader returned, for debugging.
    """

    readings: tuple[tuple[str, float], ...]


def torso_crop(frame: ImageArray, box: Box) -> ImageArray:
    """Cut the chest out of a player box and upscale it for OCR.

    Args:
        frame: BGR frame.
        box: Player box, (x1, y1, x2, y2) pixels.

    Returns:
        The chest crop at OCR_UPSCALE times its size; empty (0x0x3) when the box is off the frame.
    """
    height_px, width_px = frame.shape[:2]
    x1, y1, x2, y2 = box
    top = int(y1 + (y2 - y1) * TORSO_TOP_FRACTION)
    bottom = int(y1 + (y2 - y1) * TORSO_BOTTOM_FRACTION)
    left, right = max(int(x1), 0), min(int(x2), width_px)
    top, bottom = max(top, 0), min(bottom, height_px)
    if right <= left or bottom <= top:
        return np.zeros((0, 0, 3), dtype=np.uint8)
    chest = frame[top:bottom, left:right]
    return np.asarray(
        cv2.resize(chest, None, fx=OCR_UPSCALE, fy=OCR_UPSCALE, interpolation=cv2.INTER_CUBIC), dtype=np.uint8
    )


def parse_number(readings: Sequence[tuple[str, float]], min_confidence: float) -> JerseyNumber | NoNumber:
    """Pick the jersey number from OCR readings.

    Args:
        readings: (text, confidence) pairs from a NumberReader.
        min_confidence: Lowest confidence accepted, [0, 1].

    Returns:
        JerseyNumber for the most confident 1-2 digit reading at or above the
        cutoff, or NoNumber when there is none.
    """
    valid = [
        (confidence, int(text))
        for text, confidence in readings
        if text.isdigit() and 1 <= len(text) <= 2 and confidence >= min_confidence
    ]
    return JerseyNumber(max(valid)[1]) if valid else NoNumber(tuple(readings))


def read_number(reader: NumberReader, frame: ImageArray, box: Box, min_confidence: float) -> JerseyNumber | NoNumber:
    """Read one player's jersey number.

    Args:
        reader: The OCR.
        frame: BGR frame.
        box: Player box, pixels.
        min_confidence: Lowest OCR confidence accepted, [0, 1].

    Returns:
        JerseyNumber, or NoNumber when the crop is empty or nothing was read confidently.
    """
    crop = torso_crop(frame, box)
    if crop.size == 0:
        return NoNumber(())
    return parse_number(reader.read_digits(crop), min_confidence)


def link_tracks_by_number(
    frame_indices: Sequence[int],
    track_ids: Sequence[Sequence[int]],
    numbers: Sequence[Sequence[int | None]],
    teams: Sequence[Sequence[Team | None]],
) -> list[list[int]]:
    """Join track pieces that carry the same jersey number and team.

    A piece is joined to an earlier piece only if they never appear in the
    same frame, so two players are never merged.

    Args:
        frame_indices: Each frame's index.
        track_ids: Track id per player per frame.
        numbers: Number read per player per frame (None when not read), aligned with track_ids.
        teams: Team per player per frame, aligned with track_ids.

    Returns:
        Track ids per frame with joined pieces renamed to their first piece's id.
        Tracks with no number or no clear team keep their id.
    """
    track_number = majority_vote(track_ids, numbers)
    track_team: dict[int, Team] = majority_vote(track_ids, teams)
    frames_of: dict[int, set[int]] = {}
    for frame_index, ids in zip(frame_indices, track_ids, strict=True):
        for track_id in ids:
            frames_of.setdefault(track_id, set()).add(frame_index)
    canonical: dict[int, int] = {}
    groups: dict[tuple[Team, int], list[int]] = {}  # (team, number) -> canonical ids, each with its frames merged
    for track_id in sorted(frames_of, key=lambda t: min(frames_of[t])):
        if track_id not in track_number or track_id not in track_team:
            continue
        key = (track_team[track_id], track_number[track_id])
        for root in groups.get(key, []):
            if not frames_of[root] & frames_of[track_id]:
                canonical[track_id] = root
                frames_of[root] |= frames_of[track_id]
                break
        else:
            groups.setdefault(key, []).append(track_id)
    return [[canonical.get(t, t) for t in ids] for ids in track_ids]


def verified_numbers(
    frame_indices: Sequence[int],
    track_ids: Sequence[Sequence[int]],
    numbers: Sequence[Sequence[int | None]],
    teams: Sequence[Sequence[Team | None]],
) -> dict[int, int]:
    """Pick the jersey number to show for each track, only where the reads agree.

    OCR misreads, and a box that overlaps another player reads that player's
    number. A track shows a number only if it has ``MIN_NUMBER_VOTES`` reads
    of it and it leads the runner-up by ``NUMBER_DOMINANCE``. Two players
    of one team on court at the same time cannot share a number, so when
    tracks of a team that appear together claim the same one, only the track
    with the most reads keeps it.

    Args:
        frame_indices: Each frame's index.
        track_ids: Track id per player per frame.
        numbers: Number read per player per frame (None when not read), aligned with track_ids.
        teams: Team per player per frame, aligned with track_ids.

    Returns:
        Track id -> number for the tracks that earn one; empty when none does.
    """
    reads: dict[int, Counter[int]] = {}
    frames_of: dict[int, set[int]] = {}
    for frame_index, ids, frame_numbers in zip(frame_indices, track_ids, numbers, strict=True):
        for track_id, number in zip(ids, frame_numbers, strict=True):
            frames_of.setdefault(track_id, set()).add(frame_index)
            if number is not None:
                reads.setdefault(track_id, Counter())[number] += 1
    track_team: dict[int, Team] = majority_vote(track_ids, teams)
    claims: list[tuple[int, int, int]] = []  # (votes, track, number)
    for track_id, counter in reads.items():
        ranked = counter.most_common(2)
        top_number, top_votes = ranked[0]
        runner_up = ranked[1][1] if len(ranked) > 1 else 0
        if track_id in track_team and top_votes >= MIN_NUMBER_VOTES and top_votes >= NUMBER_DOMINANCE * runner_up:
            claims.append((top_votes, track_id, top_number))
    shown: dict[int, int] = {}
    for _, track_id, number in sorted(claims, reverse=True):
        rivals = [
            other
            for other, other_number in shown.items()
            if other_number == number
            and track_team[other] == track_team[track_id]
            and frames_of[other] & frames_of[track_id]
        ]
        if not rivals:
            shown[track_id] = number
    return shown


def _top_number(numbers: Sequence[int | None]) -> int | None:
    """Return the number read at least ``MIN_SWAP_READS`` times that leads, else None."""
    ranked = Counter(n for n in numbers if n is not None).most_common(2)
    if not ranked or ranked[0][1] < MIN_SWAP_READS or (len(ranked) > 1 and ranked[1][1] == ranked[0][1]):
        return None
    return ranked[0][0]


def split_swapped_tracks(
    track_ids: Sequence[Sequence[int]],
    numbers: Sequence[Sequence[int | None]],
    teams: Sequence[Sequence[Team | None]],
) -> list[list[int]]:
    """Give a different player their own track when the tracker swapped two who stood close together.

    A swap shows as a stretch of one track where both the team and the jersey number read
    differ from the rest of the track. Either alone can be an overlapped box misread
    (a defender's box carries the shooter's colors), so both must differ: the stretch is
    at least ``MIN_SWAP_RUN_FRAMES`` frames of one team, its number is read at least
    ``MIN_SWAP_READS`` times, and the rest of the track reads a different number on the
    other team.

    Args:
        track_ids: Track id per player per frame.
        numbers: Number read per player per frame (None when not read), aligned with track_ids.
        teams: Team per player per frame (None when unknown), aligned with track_ids.

    Returns:
        Track ids per frame; a swapped-in stretch gets a new id (above every existing one).
        Unchanged when no track shows a swap.
    """
    entries: dict[int, list[tuple[int, int]]] = {}  # track -> (frame, slot) in frame order
    for frame, ids in enumerate(track_ids):
        for slot, track_id in enumerate(ids):
            entries.setdefault(track_id, []).append((frame, slot))
    result = [list(ids) for ids in track_ids]
    next_id = max((t for ids in track_ids for t in ids), default=-1) + 1
    for entry_list in entries.values():
        team_seq = [teams[f][s] for f, s in entry_list]
        number_seq = [numbers[f][s] for f, s in entry_list]
        runs: list[tuple[int, int, Team]] = []  # (first, last, team), indexes into entry_list
        for index, team in enumerate(team_seq):
            if team is None:
                continue
            if runs and runs[-1][2] == team and all(t is None for t in team_seq[runs[-1][1] + 1 : index]):
                runs[-1] = (runs[-1][0], index, team)
            else:
                runs.append((index, index, team))
        for first, last, team in runs:
            if last - first + 1 < MIN_SWAP_RUN_FRAMES:
                continue
            inside = _top_number(number_seq[first : last + 1])
            rest_numbers = number_seq[:first] + number_seq[last + 1 :]
            rest_teams = [t for t in team_seq[:first] + team_seq[last + 1 :] if t is not None]
            rest = _top_number(rest_numbers)
            if inside is None or rest is None or inside == rest or not rest_teams:
                continue
            if Counter(rest_teams).most_common(1)[0][0] == team:
                continue
            for frame, slot in entry_list[first : last + 1]:
                result[frame][slot] = next_id
            next_id += 1
    return result


def join_unread_tracks(
    frame_indices: Sequence[int],
    track_ids: Sequence[Sequence[int]],
    positions: Sequence[Sequence[CourtPoint]],
    numbers: Sequence[Sequence[int | None]],
    teams: Sequence[Sequence[Team | None]],
) -> list[list[int]]:
    """Give a track piece with no number read the id of the numbered player it continues.

    A player is often read on only part of the clip: the other part is a separate
    piece with no readable number. If such a piece starts (or ends) a short while
    after (before) a numbered piece of the same team ends (starts), never shares a
    frame with it, and is reachable at a running pace, it is that player, so it takes
    the numbered piece's id and so, later, its number. A piece that two numbered
    players could equally be is left alone.

    Args:
        frame_indices: Each frame's index, increasing.
        track_ids: Track id per player per frame.
        positions: Court position (x_ft, y_ft) per player per frame, aligned with track_ids.
        numbers: Number read per player per frame (None when not read), aligned with track_ids.
        teams: Team per player per frame, aligned with track_ids.

    Returns:
        Track ids per frame, with each joined piece renamed to the numbered piece's id.
    """
    track_number = majority_vote(track_ids, numbers)
    track_team: dict[int, Team] = majority_vote(track_ids, teams)
    seen_at: dict[int, dict[int, CourtPoint]] = {}
    for frame_index, ids, frame_positions in zip(frame_indices, track_ids, positions, strict=True):
        for track_id, position in zip(ids, frame_positions, strict=True):
            seen_at.setdefault(track_id, {})[frame_index] = position
    canonical: dict[int, int] = {}
    for unread in sorted(seen_at, key=lambda t: min(seen_at[t])):
        if unread in track_number or unread not in track_team:
            continue
        fits = sorted(
            (fit, root)
            for root in seen_at
            if root in track_number and track_team.get(root) == track_team[unread]
            if (fit := _join_fit(seen_at[root], seen_at[unread])) is not None
        )
        if not fits or (len(fits) > 1 and fits[1][0] - fits[0][0] < JOIN_AMBIGUITY_FT):
            continue
        canonical[unread] = fits[0][1]
        seen_at[fits[0][1]].update(seen_at[unread])
    return [[canonical.get(t, t) for t in ids] for ids in track_ids]


def _join_fit(root: dict[int, CourtPoint], unread: dict[int, CourtPoint]) -> float | None:
    """Return how far the unread piece is beyond what running allows from the numbered piece, or None.

    Args:
        root: Numbered piece: frame index -> position.
        unread: Unread piece: frame index -> position.

    Returns:
        Feet by which the pieces' gap in space is under the reach allowed by their gap in time (smaller is a
        closer fit; may be negative), or None when they share a frame or sit more than ``MAX_JOIN_GAP_FRAMES``
        apart in time or beyond reach.
    """
    if root.keys() & unread.keys():
        return None
    if min(unread) > max(root):
        gap_frames = min(unread) - max(root)
        distance_ft = math.dist(root[max(root)], unread[min(unread)])
    elif max(unread) < min(root):
        gap_frames = min(root) - max(unread)
        distance_ft = math.dist(unread[max(unread)], root[min(root)])
    else:
        return None  # interleaved in time: two players, or one gap too tangled to call
    reach_ft = MAX_JOIN_SPEED_FT_PER_FRAME * gap_frames + JOIN_SLACK_FT
    if gap_frames > MAX_JOIN_GAP_FRAMES or distance_ft > reach_ft:
        return None
    return distance_ft - reach_ft

"""Tests for court_map.jerseys, with a scripted reader instead of OCR."""

from __future__ import annotations

import numpy as np

from court_map.io import ImageArray
from court_map.jerseys import (
    OCR_UPSCALE,
    JerseyNumber,
    NoNumber,
    NoNumberReader,
    join_unread_tracks,
    link_tracks_by_number,
    parse_number,
    read_number,
    split_swapped_tracks,
    torso_crop,
    verified_numbers,
)
from court_map.teams import Team

FRAME = np.zeros((100, 200, 3), dtype=np.uint8)


class _Scripted:
    def __init__(self, readings: list[tuple[str, float]]) -> None:
        self.readings, self.seen = readings, (0, 0)

    def read_digits(self, image: ImageArray) -> list[tuple[str, float]]:
        self.seen = image.shape[:2]
        return self.readings


def test_torso_crop_size_and_clipping() -> None:
    assert torso_crop(FRAME, (10, 0, 30, 80)).shape == (30 * OCR_UPSCALE, 20 * OCR_UPSCALE, 3)  # rows 10..40
    assert torso_crop(FRAME, (190, 0, 260, 80)).shape[1] == 10 * OCR_UPSCALE  # clipped at the right edge
    assert torso_crop(FRAME, (300, 0, 320, 80)).size == 0  # off the frame


def test_parse_number_best_valid_reading() -> None:
    assert parse_number([("3", 0.7), ("34", 0.9)], 0.6) == JerseyNumber(34)
    assert parse_number([("07", 0.9)], 0.6) == JerseyNumber(7)


def test_parse_number_rejects_low_long_and_empty() -> None:
    assert parse_number([("3", 0.5)], 0.6) == NoNumber((("3", 0.5),))
    assert parse_number([("123", 0.9)], 0.6) == NoNumber((("123", 0.9),))
    assert parse_number([("6", 0.6)], 0.6) == JerseyNumber(6)  # at the cutoff
    assert parse_number([], 0.6) == NoNumber(())


def test_read_number_crops_then_parses() -> None:
    reader = _Scripted([("2", 1.0)])
    assert read_number(reader, FRAME, (10, 0, 30, 80), 0.6) == JerseyNumber(2)
    assert reader.seen == (30 * OCR_UPSCALE, 20 * OCR_UPSCALE)


def test_read_number_empty_crop_and_no_reader() -> None:
    assert read_number(_Scripted([("2", 1.0)]), FRAME, (300, 0, 320, 80), 0.6) == NoNumber(())
    assert read_number(NoNumberReader(), FRAME, (10, 0, 30, 80), 0.6) == NoNumber(())


def test_link_joins_pieces_with_same_number_and_team() -> None:
    # track 0 (number 6) vanishes, comes back as track 2; track 1 is someone else
    ids = [[0, 1], [0, 1], [1], [2, 1], [2, 1]]
    numbers: list[list[int | None]] = [[6, None], [None, 3], [None], [6, None], [None, None]]
    teams: list[list[Team | None]] = [[0, 1], [0, 1], [1], [0, 1], [0, 1]]
    assert link_tracks_by_number(range(5), ids, numbers, teams) == [[0, 1], [0, 1], [1], [0, 1], [0, 1]]


def test_link_never_joins_overlapping_or_other_team() -> None:
    ids = [[0, 1], [0, 1]]
    assert link_tracks_by_number(range(2), ids, [[6, 6], [6, 6]], [[0, 0], [0, 0]]) == ids  # same frames
    assert link_tracks_by_number(range(2), [[0], [1]], [[6], [6]], [[0], [1]]) == [[0], [1]]  # other team


def test_link_leaves_unnumbered_tracks_and_empty() -> None:
    assert link_tracks_by_number(range(2), [[0], [1]], [[None], [None]], [[0], [0]]) == [[0], [1]]
    assert link_tracks_by_number([], [], [], []) == []


def _reads(track: int, number: int, count: int, frame_start: int = 0) -> list[tuple[int, int, int]]:
    """(frame, track, number) reads of one track."""
    return [(frame_start + i, track, number) for i in range(count)]


def _verify(reads: list[tuple[int, int, int]], team_of: dict[int, int]) -> dict[int, int]:
    frames = sorted({frame for frame, _, _ in reads})
    track_ids = [[t for f, t, _ in reads if f == frame] for frame in frames]
    numbers: list[list[int | None]] = [[n for f, _, n in reads if f == frame] for frame in frames]
    teams: list[list[Team | None]] = [[team_of[t] for t in ids] for ids in track_ids]  # type: ignore[misc]
    return verified_numbers(frames, track_ids, numbers, teams)


def test_verified_numbers_needs_enough_clear_reads() -> None:
    assert _verify(_reads(0, 6, 5), {0: 1}) == {0: 6}
    assert _verify(_reads(0, 6, 4), {0: 1}) == {}  # too few reads
    mixed = _reads(0, 34, 6) + _reads(0, 9, 5, 100)
    assert _verify(mixed, {0: 1}) == {}  # 6 is not 1.25 x 5
    assert _verify(_reads(0, 34, 10) + _reads(0, 9, 4, 100), {0: 1}) == {0: 34}


def test_verified_numbers_one_player_per_number_and_team_at_a_time() -> None:
    reads = _reads(0, 2, 17) + _reads(1, 2, 13)  # both on court together
    assert _verify(reads, {0: 0, 1: 0}) == {0: 2}  # the one with more reads keeps it
    assert _verify(reads, {0: 0, 1: 1}) == {0: 2, 1: 2}  # other teams can share a number


def test_verified_numbers_same_number_in_separate_stretches_is_one_player() -> None:
    reads = _reads(0, 4, 6) + _reads(1, 4, 6, 100)
    assert _verify(reads, {0: 0, 1: 0}) == {0: 4, 1: 4}


def test_verified_numbers_no_reads() -> None:
    assert verified_numbers([], [], [], []) == {}
    assert verified_numbers([0], [[0]], [[None]], [[0]]) == {}


def _split(
    team_runs: list[tuple[int, int | None, int]], track: int = 0
) -> tuple[list[list[int]], list[list[int | None]], list[list[Team | None]]]:
    """One track through frames built from (team, number, frame count) runs."""
    teams: list[list[Team | None]] = []
    numbers: list[list[int | None]] = []
    for team, number, count in team_runs:
        teams += [[team]] * count  # type: ignore[list-item]
        numbers += [[number]] * count
    return [[track]] * len(teams), numbers, teams


def test_split_swapped_tracks_new_team_and_new_number_is_a_different_player() -> None:
    track_ids, numbers, teams = _split([(1, 34, 10), (0, 9, 25), (1, 34, 10)])
    result = split_swapped_tracks(track_ids, numbers, teams)
    assert [ids[0] for ids in result] == [0] * 10 + [1] * 25 + [0] * 10


def test_split_swapped_tracks_needs_both_team_and_number_to_differ() -> None:
    same_number = _split([(1, 34, 10), (0, 34, 25), (1, 34, 10)])
    assert split_swapped_tracks(*same_number) == same_number[0]
    no_number = _split([(1, 34, 10), (0, None, 25), (1, 34, 10)])
    assert split_swapped_tracks(*no_number) == no_number[0]
    same_team = _split([(1, 34, 10), (1, 9, 25), (1, 34, 10)])
    assert split_swapped_tracks(*same_team) == same_team[0]


def test_split_swapped_tracks_short_runs_and_empty_input_are_left_alone() -> None:
    short = _split([(1, 34, 10), (0, 9, 10), (1, 34, 10)])  # 10 < MIN_SWAP_RUN_FRAMES
    assert split_swapped_tracks(*short) == short[0]
    assert split_swapped_tracks([], [], []) == []


type _Row = tuple[int, float, int | None, Team | None]  # track id, x_ft, number read, team


def _join(frames: dict[int, list[_Row]]) -> list[list[int]]:
    """Run join_unread_tracks on {frame: rows} with every player at y = 0 ft."""
    indices = sorted(frames)
    return join_unread_tracks(
        indices,
        [[row[0] for row in frames[i]] for i in indices],
        [[(row[1], 0.0) for row in frames[i]] for i in indices],
        [[row[2] for row in frames[i]] for i in indices],
        [[row[3] for row in frames[i]] for i in indices],
    )


def test_join_unread_gives_the_numbered_pieces_id_to_the_piece_that_follows() -> None:
    frames: dict[int, list[_Row]] = {
        0: [(1, 10.0, 9, 0)],
        1: [(1, 10.5, 9, 0)],
        5: [(2, 12.0, None, 0)],  # 4 frames later, 1.5 ft on: running pace
        6: [(2, 12.5, None, 0)],
    }
    assert _join(frames) == [[1], [1], [1], [1]]


def test_join_unread_also_works_backwards_in_time() -> None:
    frames: dict[int, list[_Row]] = {0: [(2, 10.0, None, 0)], 3: [(1, 11.0, 9, 0)], 4: [(1, 11.5, 9, 0)]}
    assert _join(frames) == [[1], [1], [1]]


def test_join_unread_leaves_far_late_overlapping_or_other_team_pieces() -> None:
    far: dict[int, list[_Row]] = {0: [(1, 10.0, 9, 0)], 5: [(2, 40.0, None, 0)]}
    assert _join(far) == [[1], [2]]
    late: dict[int, list[_Row]] = {0: [(1, 10.0, 9, 0)], 100: [(2, 10.0, None, 0)]}
    assert _join(late) == [[1], [2]]
    same_frame: dict[int, list[_Row]] = {0: [(1, 10.0, 9, 0), (2, 11.0, None, 0)], 1: [(1, 10.0, 9, 0)]}
    assert _join(same_frame) == [[1, 2], [1]]
    other_team: dict[int, list[_Row]] = {0: [(1, 10.0, 9, 0)], 3: [(2, 11.0, None, 1)]}
    assert _join(other_team) == [[1], [2]]


def test_join_unread_skips_pieces_with_a_number_or_no_team_and_ambiguous_fits() -> None:
    read: dict[int, list[_Row]] = {0: [(1, 10.0, 9, 0)], 3: [(2, 11.0, 7, 0)]}
    assert _join(read) == [[1], [2]]
    no_team: dict[int, list[_Row]] = {0: [(1, 10.0, 9, 0)], 3: [(2, 11.0, None, None)]}
    assert _join(no_team) == [[1], [2]]
    ambiguous: dict[int, list[_Row]] = {
        0: [(1, 10.0, 9, 0), (3, 10.5, 7, 0)],
        3: [(2, 11.0, None, 0)],
    }
    assert _join(ambiguous) == [[1, 3], [2]]


def test_join_unread_empty_input() -> None:
    assert join_unread_tracks([], [], [], [], []) == []

"""Tests for court_map.io, writing real files to pytest's temporary folder."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from court_map.io import (
    CSV_COLUMNS,
    EVENT_COLUMNS,
    CsvWriteFailed,
    CsvWritten,
    EventRow,
    FrameSizeChanged,
    ImageArray,
    NoFrames,
    PositionRow,
    VideoNotFound,
    VideoSource,
    VideoUnreadable,
    VideoWritten,
    iter_frames,
    open_video,
    position_to_csv_row,
    write_events_csv,
    write_positions_csv,
    write_video,
)

FPS = 30.0
WIDTH, HEIGHT = 160, 96


def _frames(count: int) -> list[ImageArray]:
    return [np.full((HEIGHT, WIDTH, 3), 20 * i, dtype=np.uint8) for i in range(count)]


def test_write_then_read_video_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "map.mp4"
    assert write_video(path, _frames(10), FPS) == VideoWritten(path, 10)
    source = open_video(path)
    assert isinstance(source, VideoSource)
    assert (source.width_px, source.height_px, source.fps) == (WIDTH, HEIGHT, FPS)
    frames = list(iter_frames(source))
    assert len(frames) == 10
    # H.264 is lossy; a flat gray frame should still come back within a few levels.
    assert abs(int(frames[5].mean()) - 100) <= 3


def test_write_video_single_frame(tmp_path: Path) -> None:
    path = tmp_path / "one.mp4"
    assert write_video(path, _frames(1), FPS) == VideoWritten(path, 1)


def test_write_video_accepts_generator(tmp_path: Path) -> None:
    path = tmp_path / "gen.mp4"
    assert write_video(path, (frame for frame in _frames(3)), FPS) == VideoWritten(path, 3)


def test_write_video_no_frames_creates_nothing(tmp_path: Path) -> None:
    path = tmp_path / "empty.mp4"
    assert write_video(path, [], FPS) == NoFrames()
    assert not path.exists()


def test_write_video_size_change_stops(tmp_path: Path) -> None:
    frames = [*_frames(2), np.zeros((50, 50, 3), dtype=np.uint8)]
    result = write_video(tmp_path / "bad.mp4", frames, FPS)
    assert result == FrameSizeChanged(frame_index=2, expected=(WIDTH, HEIGHT), received=(50, 50))


def test_open_video_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "missing.mp4"
    assert open_video(path) == VideoNotFound(path)


def test_open_video_not_a_video(tmp_path: Path) -> None:
    path = tmp_path / "notes.mp4"
    path.write_text("not a video")
    assert open_video(path) == VideoUnreadable(path)


def test_position_to_csv_row_player_and_ball() -> None:
    assert position_to_csv_row(PositionRow(3, "player", 12.3456, 7.0, 1, True)) == [
        "3",
        "player",
        "12.35",
        "7.00",
        "1",
        "1",
    ]
    assert position_to_csv_row(PositionRow(3, "ball", 0.0, 50.0, None, False)) == [
        "3",
        "ball",
        "0.00",
        "50.00",
        "",
        "0",
    ]


def test_write_positions_csv_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "positions.csv"
    rows = [PositionRow(0, "player", 10.0, 20.0, 0, True), PositionRow(0, "ball", 10.5, 20.5, None, False)]
    assert write_positions_csv(path, rows) == CsvWritten(path, 2)
    with path.open() as file:
        read = list(csv.reader(file))
    assert read[0] == list(CSV_COLUMNS)
    assert read[1:] == [["0", "player", "10.00", "20.00", "0", "1"], ["0", "ball", "10.50", "20.50", "", "0"]]


def test_write_positions_csv_empty_writes_header(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    assert write_positions_csv(path, []) == CsvWritten(path, 0)
    assert path.read_text().strip() == ",".join(CSV_COLUMNS)


def test_write_positions_csv_missing_folder(tmp_path: Path) -> None:
    path = tmp_path / "no_such_folder" / "positions.csv"
    result = write_positions_csv(path, [])
    assert isinstance(result, CsvWriteFailed) and result.path == path


def test_write_events_csv_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "events.csv"
    rows = [
        EventRow("pass", 1, 5, 9, (10.0, 20.0), (30.5, 40.25)),
        EventRow("shot", None, 12, 40, (1.0, 2.0), (5.25, 25.0)),
    ]
    assert write_events_csv(path, rows) == CsvWritten(path, 2)
    with path.open() as file:
        read = list(csv.reader(file))
    assert read[0] == list(EVENT_COLUMNS)
    assert read[1] == ["pass", "1", "5", "9", "10.00", "20.00", "30.50", "40.25"]
    assert read[2] == ["shot", "", "12", "40", "1.00", "2.00", "5.25", "25.00"]


def test_write_events_csv_empty_and_missing_folder(tmp_path: Path) -> None:
    path = tmp_path / "events.csv"
    assert write_events_csv(path, []) == CsvWritten(path, 0)
    assert path.read_text().strip() == ",".join(EVENT_COLUMNS)
    bad = tmp_path / "no_such_folder" / "events.csv"
    result = write_events_csv(bad, [])
    assert isinstance(result, CsvWriteFailed) and result.path == bad

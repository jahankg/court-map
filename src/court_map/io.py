"""Read the input clip and write the MP4 map and the positions CSV.

This is the I/O edge of the project. Frames are BGR uint8 images.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from court_map.teams import Team

ImageArray = NDArray[np.uint8]

VIDEO_CODEC: str = "avc1"  # H.264, written by macOS AVFoundation; plays on LinkedIn and in browsers
CSV_COLUMNS: tuple[str, ...] = ("frame", "label", "x_ft", "y_ft", "team", "is_owner")


@dataclass(frozen=True)
class VideoSource:
    """An opened input video.

    Attributes:
        capture: The OpenCV reader.
        fps: Frames per second reported by the file.
        frame_count: Frames reported by the file (may be approximate for some codecs).
        width_px: Frame width, pixels.
        height_px: Frame height, pixels.
    """

    capture: cv2.VideoCapture
    fps: float
    frame_count: int
    width_px: int
    height_px: int


@dataclass(frozen=True)
class VideoNotFound:
    """No file exists at the path.

    Attributes:
        path: The path given.
    """

    path: Path


@dataclass(frozen=True)
class VideoUnreadable:
    """A file exists but OpenCV cannot decode it as video.

    Attributes:
        path: The path given.
    """

    path: Path


type VideoOpenResult = VideoSource | VideoNotFound | VideoUnreadable


@dataclass(frozen=True)
class VideoWritten:
    """The output video was written.

    Attributes:
        path: Where it was written.
        frame_count: Frames written.
    """

    path: Path
    frame_count: int


@dataclass(frozen=True)
class NoFrames:
    """There were no frames to write, so no file was created."""


@dataclass(frozen=True)
class WriterUnavailable:
    """OpenCV could not open a writer for this path and codec.

    Attributes:
        path: The output path.
        codec: The FourCC code tried.
    """

    path: Path
    codec: str


@dataclass(frozen=True)
class FrameSizeChanged:
    """A frame's size differed from the first frame's; writing stopped there.

    Attributes:
        frame_index: 0-based index of the bad frame.
        expected: (width_px, height_px) of the first frame.
        received: (width_px, height_px) of the bad frame.
    """

    frame_index: int
    expected: tuple[int, int]
    received: tuple[int, int]


type VideoWriteResult = VideoWritten | NoFrames | WriterUnavailable | FrameSizeChanged


type RowLabel = Literal["player", "player_inferred", "ball", "ball_held", "ball_in_flight"]


@dataclass(frozen=True)
class PositionRow:
    """One detected object in one frame, in court coordinates.

    Attributes:
        frame: 0-based frame number.
        label: "player" (detected) or "player_inferred" (placed from the rest of the clip); or for the ball "ball" (detected), "ball_held" (on its holder) or "ball_in_flight" (interpolated).
        x_ft: Position along the court length, feet.
        y_ft: Position across the court width, feet.
        team: 0 or 1; None for the ball and for people with no team (written as an empty cell).
        is_owner: True for the player who has the ball this frame.
    """

    frame: int
    label: RowLabel
    x_ft: float
    y_ft: float
    team: Team | None
    is_owner: bool


@dataclass(frozen=True)
class CsvWritten:
    """The CSV was written.

    Attributes:
        path: Where it was written.
        row_count: Data rows written (excluding the header).
    """

    path: Path
    row_count: int


@dataclass(frozen=True)
class CsvWriteFailed:
    """The operating system refused the write.

    Attributes:
        path: The output path.
        reason: The operating system's message.
    """

    path: Path
    reason: str


type CsvWriteResult = CsvWritten | CsvWriteFailed


def open_video(path: Path) -> VideoOpenResult:
    """Open a video file for reading.

    Args:
        path: The clip to read.

    Returns:
        VideoSource with the reader and its properties.
        VideoNotFound if the file does not exist.
        VideoUnreadable if OpenCV cannot decode it.
    """
    if not path.is_file():
        return VideoNotFound(path)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return VideoUnreadable(path)
    return VideoSource(
        capture=capture,
        fps=capture.get(cv2.CAP_PROP_FPS),
        frame_count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        width_px=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height_px=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )


def iter_frames(source: VideoSource) -> Iterator[ImageArray]:
    """Yield the video's frames in order, then release the reader.

    Args:
        source: An opened video.

    Yields:
        Each frame, BGR uint8, shape (height, width, 3).
    """
    try:
        while True:
            ok, frame = source.capture.read()
            if not ok:
                return
            yield np.asarray(frame, dtype=np.uint8)
    finally:
        source.capture.release()


def write_video(path: Path, frames: Iterable[ImageArray], fps: float) -> VideoWriteResult:
    """Write frames to an H.264 MP4, sized from the first frame.

    Args:
        path: Output path; its folder must exist.
        frames: Frames to write, all the same size; may be a generator.
        fps: Output frame rate, frames per second.

    Returns:
        VideoWritten with the frame count.
        NoFrames if ``frames`` is empty (no file is created).
        WriterUnavailable if OpenCV cannot open a writer.
        FrameSizeChanged if a later frame differs in size; frames before it are kept.
    """
    iterator = iter(frames)
    first = next(iterator, None)
    if first is None:
        return NoFrames()
    size = (first.shape[1], first.shape[0])
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*VIDEO_CODEC), fps, size)
    if not writer.isOpened():
        return WriterUnavailable(path, VIDEO_CODEC)
    try:
        writer.write(first)
        count = 1
        for frame in iterator:
            received = (frame.shape[1], frame.shape[0])
            if received != size:
                return FrameSizeChanged(frame_index=count, expected=size, received=received)
            writer.write(frame)
            count += 1
    finally:
        writer.release()
    return VideoWritten(path, count)


def position_to_csv_row(row: PositionRow) -> list[str]:
    """Format one position as CSV cells.

    Args:
        row: The position.

    Returns:
        Cells in ``CSV_COLUMNS`` order; feet to 2 decimals (0.01 ft is about 3 mm),
        team empty when None, is_owner as 1 or 0.
    """
    team = "" if row.team is None else str(row.team)
    return [str(row.frame), row.label, f"{row.x_ft:.2f}", f"{row.y_ft:.2f}", team, "1" if row.is_owner else "0"]


EVENT_COLUMNS: tuple[str, ...] = (
    "kind",
    "team",
    "start_frame",
    "end_frame",
    "from_x_ft",
    "from_y_ft",
    "to_x_ft",
    "to_y_ft",
)


@dataclass(frozen=True)
class EventRow:
    """One pass or shot as a CSV row.

    Attributes:
        kind: "pass" or "shot".
        team: The team that passed or shot, None when unknown.
        start_frame: Last frame the ball was with the passer or shooter.
        end_frame: First frame the receiver had it, or the ball was seen at the hoop.
        from_ft: Where the ball left, (x_ft, y_ft).
        to_ft: Where it arrived (the receiver or the basket), (x_ft, y_ft).
    """

    kind: Literal["pass", "shot"]
    team: Team | None
    start_frame: int
    end_frame: int
    from_ft: tuple[float, float]
    to_ft: tuple[float, float]


def event_to_csv_row(row: EventRow) -> list[str]:
    """Format an event as CSV cells: feet with 2 decimals, an empty cell for an unknown team.

    Args:
        row: The event.

    Returns:
        The cells, in ``EVENT_COLUMNS`` order.
    """
    return [
        row.kind,
        "" if row.team is None else str(row.team),
        str(row.start_frame),
        str(row.end_frame),
        f"{row.from_ft[0]:.2f}",
        f"{row.from_ft[1]:.2f}",
        f"{row.to_ft[0]:.2f}",
        f"{row.to_ft[1]:.2f}",
    ]


def write_events_csv(path: Path, rows: Sequence[EventRow]) -> CsvWriteResult:
    """Write passes and shots to a CSV with a header row.

    Args:
        path: Output path; its folder must exist.
        rows: Events, written in the given order; may be empty (header only).

    Returns:
        CsvWritten with the row count.
        CsvWriteFailed if the operating system refuses the write.
    """
    try:
        with path.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(EVENT_COLUMNS)
            writer.writerows(event_to_csv_row(row) for row in rows)
    except OSError as error:
        return CsvWriteFailed(path, error.strerror or str(error))
    return CsvWritten(path, len(rows))


def write_positions_csv(path: Path, rows: Sequence[PositionRow]) -> CsvWriteResult:
    """Write positions to a CSV with a header row.

    Args:
        path: Output path; its folder must exist.
        rows: Positions, written in the given order; may be empty (header only).

    Returns:
        CsvWritten with the row count.
        CsvWriteFailed if the operating system refuses the write.
    """
    try:
        with path.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(CSV_COLUMNS)
            writer.writerows(position_to_csv_row(row) for row in rows)
    except OSError as error:
        return CsvWriteFailed(path, error.strerror or str(error))
    return CsvWritten(path, len(rows))

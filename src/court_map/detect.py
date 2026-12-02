"""Detect players, referees and the ball with a pretrained model.

Each frame is run at several input resolutions and the detections are merged
with IoU-based non-maximum suppression (NMS). The higher resolution finds
small or bunched players (in the paint) and the ball; the lower one finds
large, close players whole.

Two models fit the ``DetectorModel`` interface. ``YoloDetector`` runs COCO
YOLO weights: "person" covers players, referees and fans alike, and "sports
ball" rarely fires on a basketball at broadcast distance. ``OnnxDetector``
runs the basketball-specific E-BARD export, which separates players from
referees, ignores the crowd and finds the ball far more often.

Boxes are (x1, y1, x2, y2) in frame pixels. IoU (intersection over union) is
a ratio in [0, 1].
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from ultralytics.engine.results import Results
from ultralytics.models.yolo import YOLO

Label = Literal["player", "referee", "ball", "hoop"]
Box = tuple[float, float, float, float]
ImageArray = NDArray[np.uint8]

COCO_PERSON_CLASS: int = 0
COCO_SPORTS_BALL_CLASS: int = 32
REFEREE_CLASS: int = 1000  # internal ids outside COCO's 0-79: COCO has no referee or hoop class
HOOP_CLASS: int = 1001
CLASS_TO_LABEL: dict[int, Label] = {
    COCO_PERSON_CLASS: "player",
    COCO_SPORTS_BALL_CLASS: "ball",
    REFEREE_CLASS: "referee",
    HOOP_CLASS: "hoop",
}
BOX_ROW_LENGTH: int = 6  # x1, y1, x2, y2, confidence, class id
DEFAULT_WEIGHTS: str = "yolo11m.pt"  # medium model: good accuracy at broadcast resolution on Apple Silicon
EBARD_INPUT_PX: int = 704  # the E-BARD YOLOv8n ONNX export has a fixed 704 x 704 input
# E-BARD classes: 0 basketball, 1 hoop, 2 player, 3 referee.
EBARD_CLASS_MAP: dict[int, int] = {0: COCO_SPORTS_BALL_CLASS, 1: HOOP_CLASS, 2: COCO_PERSON_CLASS, 3: REFEREE_CLASS}
LETTERBOX_FILL: int = 114  # gray padding value Ultralytics models are trained with
YOLO_BOX_VALUES: int = 4  # cx, cy, w, h before the per-class scores in a raw YOLOv8 output column


@dataclass(frozen=True)
class Detection:
    """One detected object in one frame.

    Attributes:
        frame_index: 0-based frame number in the clip.
        box: (x1, y1, x2, y2) in pixels, x1 <= x2 and y1 <= y2.
        label: "player" (any person for COCO models), "referee" or "hoop" (E-BARD only), or "ball".
        confidence: Model confidence in [0, 1].
    """

    frame_index: int
    box: Box
    label: Label
    confidence: float


class DetectorModel(Protocol):
    """A detector that returns boxes as plain arrays; ``YoloDetector`` is the real one."""

    def predict_boxes(
        self, frame: ImageArray, *, image_size: int, min_confidence: float, classes: list[int], device: str
    ) -> NDArray[np.float32]:
        """Run detection on one frame.

        Returns:
            Rows of (x1, y1, x2, y2, confidence, coco_class_id), shape (N, 6).
        """
        ...


class YoloDetector:
    """Adapter from ``ultralytics.YOLO`` to ``DetectorModel``."""

    def __init__(self, weights: str = DEFAULT_WEIGHTS) -> None:
        """Load pretrained YOLO weights (downloaded by ultralytics on first use).

        Args:
            weights: A weights file path or an ultralytics model name such as "yolo11m.pt".

        Raises:
            Exceptions from ultralytics propagate (missing file, failed download): this is the I/O edge.
        """
        self._model = YOLO(weights)

    def predict_boxes(
        self, frame: ImageArray, *, image_size: int, min_confidence: float, classes: list[int], device: str
    ) -> NDArray[np.float32]:
        """Run YOLO on one frame and return its boxes as an (N, 6) array.

        Args:
            frame: BGR frame, shape (H, W, 3), uint8.
            image_size: Model input size, pixels (long side).
            min_confidence: Drop boxes below this confidence.
            classes: COCO class ids to keep.
            device: Torch device name.

        Returns:
            Rows of (x1, y1, x2, y2, confidence, coco_class_id), shape (N, 6).
        """
        rows = [np.zeros((0, BOX_ROW_LENGTH), dtype=np.float32)]
        results = self._model.predict(
            frame, imgsz=image_size, conf=min_confidence, classes=classes, device=device, verbose=False
        )
        for result in results:
            if isinstance(result, Results) and result.boxes is not None:
                # Without tracking, Boxes.data columns are exactly x1, y1, x2, y2, confidence, class.
                data = result.boxes.data
                array = data.cpu().numpy() if isinstance(data, torch.Tensor) else data
                rows.append(np.asarray(array, dtype=np.float32))
        return np.vstack(rows)


def letterbox(frame: ImageArray, size_px: int) -> tuple[ImageArray, float]:
    """Scale a frame to fit a square model input, padding the bottom and right.

    Args:
        frame: BGR frame, shape (H, W, 3), uint8.
        size_px: Side of the square input, pixels.

    Returns:
        (canvas of shape (size_px, size_px, 3), scale) where model pixels = frame pixels * scale.
    """
    height, width = frame.shape[:2]
    scale = size_px / max(height, width)
    scaled_width, scaled_height = round(width * scale), round(height * scale)
    canvas = np.full((size_px, size_px, 3), LETTERBOX_FILL, dtype=np.uint8)
    canvas[:scaled_height, :scaled_width] = cv2.resize(frame, (scaled_width, scaled_height))
    return canvas, scale


def decode_yolo_rows(
    output: NDArray[np.float32], scale: float, class_map: dict[int, int], min_confidence: float
) -> NDArray[np.float32]:
    """Turn a raw YOLOv8 output into detector rows in frame pixels.

    Each column keeps its best-scoring class. Classes missing from class_map
    (for example E-BARD's hoop) are dropped.

    Args:
        output: Raw model output, shape (4 + class_count, N): cx, cy, w, h in
            model pixels, then one score per class.
        scale: The letterbox scale (model pixels per frame pixel).
        class_map: Model class index -> class id used by ``CLASS_TO_LABEL``.
        min_confidence: Drop columns whose best score is below this, in [0, 1].

    Returns:
        Rows of (x1, y1, x2, y2, confidence, class_id), shape (N, 6), without
        NMS (neighbouring anchors overlap; ``merge_nms`` removes them). N may be 0.
    """
    scores = output[YOLO_BOX_VALUES:]
    best_class = scores.argmax(axis=0) if scores.shape[1] else np.zeros(0, dtype=np.int64)
    confidence = scores.max(axis=0) if scores.shape[1] else np.zeros(0, dtype=np.float32)
    keep = (confidence >= min_confidence) & np.isin(best_class, list(class_map))
    center_x, center_y, width, height = output[:YOLO_BOX_VALUES, keep]
    class_ids = np.array([class_map[int(c)] for c in best_class[keep]], dtype=np.float32)
    corners = (
        np.stack([center_x - width / 2, center_y - height / 2, center_x + width / 2, center_y + height / 2]) / scale
    )
    return np.column_stack([corners.T, confidence[keep], class_ids]).astype(np.float32).reshape(-1, BOX_ROW_LENGTH)


class OnnxDetector:
    """Adapter from a YOLOv8 ONNX export, run by OpenCV's DNN module, to ``DetectorModel``.

    Made for the E-BARD basketball model, which is trained on NBA broadcast
    frames: it ignores fans and labels referees separately.
    """

    def __init__(
        self, path: Path, input_size_px: int = EBARD_INPUT_PX, class_map: dict[int, int] = EBARD_CLASS_MAP
    ) -> None:
        """Load the ONNX network.

        Args:
            path: The .onnx file.
            input_size_px: The export's fixed square input side, pixels.
            class_map: Model class index -> class id used by ``CLASS_TO_LABEL``.

        Raises:
            cv2.error from OpenCV propagates (missing or invalid file): this is the I/O edge.
        """
        self._net = cv2.dnn.readNetFromONNX(str(path))
        self._input_size_px = input_size_px
        self._class_map = class_map

    def predict_boxes(
        self, frame: ImageArray, *, image_size: int, min_confidence: float, classes: list[int], device: str
    ) -> NDArray[np.float32]:
        """Run the network on one frame.

        Args:
            frame: BGR frame, shape (H, W, 3), uint8.
            image_size: Ignored: the export's input size is fixed (use image_sizes=(input_size_px,)).
            min_confidence: Drop detections below this confidence, in [0, 1].
            classes: Class ids (as in ``CLASS_TO_LABEL``) to keep.
            device: Ignored: OpenCV DNN runs on the CPU.

        Returns:
            Rows of (x1, y1, x2, y2, confidence, class_id), shape (N, 6).
        """
        canvas, scale = letterbox(frame, self._input_size_px)
        self._net.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True))
        output = np.asarray(self._net.forward(), dtype=np.float32)[0]
        rows = decode_yolo_rows(output, scale, self._class_map, min_confidence)
        return rows[np.isin(rows[:, 5], classes)]


TileBox = tuple[int, int, int, int]
BALL_TILE_COLUMNS: int = (
    3  # 3 x 2 tiles: each 1080p tile reaches the 704 px model input near 1:1, so the ball is ~2x bigger
)
BALL_TILE_ROWS: int = 2
BALL_TILE_OVERLAP: float = (
    0.15  # fraction of a tile shared with its neighbour, so a ball on a seam is whole in one tile
)


def tile_boxes(height_px: int, width_px: int, columns: int, rows: int, overlap: float) -> list[TileBox]:
    """Split a frame into an evenly spaced, overlapping grid of tiles.

    Args:
        height_px: Frame height, pixels.
        width_px: Frame width, pixels.
        columns: Tiles across (>= 1).
        rows: Tiles down (>= 1).
        overlap: Fraction of a tile's side shared with its neighbour, in [0, 1).

    Returns:
        (x1, y1, x2, y2) integer pixel tiles, row by row; together they cover the frame.
        One tile (the whole frame) for a 1 x 1 grid.
    """
    tile_width = round(width_px / (columns - (columns - 1) * overlap))
    tile_height = round(height_px / (rows - (rows - 1) * overlap))
    lefts = np.linspace(0, width_px - tile_width, columns).round().astype(int)
    tops = np.linspace(0, height_px - tile_height, rows).round().astype(int)
    return [(int(x), int(y), int(x) + tile_width, int(y) + tile_height) for y in tops for x in lefts]


class TiledBallDetector:
    """Wrap a ``DetectorModel`` to also look for the ball in zoomed tiles.

    A fixed-input model shrinks a 1080p frame to about a third, leaving the
    ball a few pixels wide. Each tile is shrunk far less. Players are only
    taken from the whole frame, since a tile edge cuts people in half.
    """

    def __init__(
        self,
        inner: DetectorModel,
        columns: int = BALL_TILE_COLUMNS,
        rows: int = BALL_TILE_ROWS,
        overlap: float = BALL_TILE_OVERLAP,
    ) -> None:
        """Keep the wrapped model and the grid.

        Args:
            inner: The model run on the frame and on each tile.
            columns: Tiles across.
            rows: Tiles down.
            overlap: Fraction of a tile shared with its neighbour, in [0, 1).
        """
        self._inner = inner
        self._columns = columns
        self._rows = rows
        self._overlap = overlap

    def predict_boxes(
        self, frame: ImageArray, *, image_size: int, min_confidence: float, classes: list[int], device: str
    ) -> NDArray[np.float32]:
        """Run the model on the whole frame, then on each tile for the ball only.

        Args:
            frame: BGR frame, shape (H, W, 3), uint8.
            image_size: Passed to the wrapped model.
            min_confidence: Drop detections below this confidence, in [0, 1].
            classes: Class ids to keep; tiles run only when it includes the ball.
            device: Passed to the wrapped model.

        Returns:
            Rows of (x1, y1, x2, y2, confidence, class_id) in frame pixels, shape (N, 6), without NMS:
            a ball seen in two tiles and the whole frame appears up to three times.
        """
        rows = [
            self._inner.predict_boxes(
                frame, image_size=image_size, min_confidence=min_confidence, classes=classes, device=device
            )
        ]
        if COCO_SPORTS_BALL_CLASS in classes:
            height, width = frame.shape[:2]
            for x1, y1, x2, y2 in tile_boxes(height, width, self._columns, self._rows, self._overlap):
                found = self._inner.predict_boxes(
                    frame[y1:y2, x1:x2],
                    image_size=image_size,
                    min_confidence=min_confidence,
                    classes=[COCO_SPORTS_BALL_CLASS],
                    device=device,
                ).copy()
                found[:, [0, 2]] += x1
                found[:, [1, 3]] += y1
                rows.append(found)
        return np.vstack(rows).astype(np.float32)


def best_device() -> str:
    """Return the fastest available torch device name.

    Returns:
        "mps" on Apple Silicon with Metal available, "cuda" with an NVIDIA GPU, else "cpu".
    """
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def iou(first: Box, second: Box) -> float:
    """Return the intersection over union of two boxes.

    Args:
        first: (x1, y1, x2, y2), pixels.
        second: (x1, y1, x2, y2), pixels.

    Returns:
        IoU in [0, 1]; 0 when the boxes do not overlap or both have zero area.
    """
    overlap_width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    overlap_height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = overlap_width * overlap_height
    area_first = (first[2] - first[0]) * (first[3] - first[1])
    area_second = (second[2] - second[0]) * (second[3] - second[1])
    union = area_first + area_second - intersection
    return intersection / union if union > 0 else 0.0


def merge_nms(detections: Sequence[Detection], iou_threshold: float) -> list[Detection]:
    """Merge overlapping detections of the same label, keeping the most confident.

    Greedy NMS per label: take the highest-confidence box, drop every box of
    that label overlapping it by more than the threshold, repeat.

    Args:
        detections: Detections from one frame, possibly from several resolutions.
        iou_threshold: Boxes with IoU above this are duplicates. 1.0 keeps everything.

    Returns:
        The kept detections, highest confidence first.
    """
    kept: list[Detection] = []
    for candidate in sorted(detections, key=lambda d: d.confidence, reverse=True):
        if all(d.label != candidate.label or iou(d.box, candidate.box) <= iou_threshold for d in kept):
            kept.append(candidate)
    return kept


def to_detections(rows: NDArray[np.float32], frame_index: int) -> list[Detection]:
    """Convert detector rows to detections, keeping only classes in ``CLASS_TO_LABEL``.

    Args:
        rows: Rows of (x1, y1, x2, y2, confidence, coco_class_id), shape (N, 6). N may be 0.
        frame_index: 0-based frame number to stamp on each detection.

    Returns:
        Detections with known labels, in input order.
    """
    detections = []
    for x1, y1, x2, y2, confidence, class_id in rows.tolist():
        label = CLASS_TO_LABEL.get(int(class_id))
        if label is not None:
            detections.append(Detection(frame_index, (x1, y1, x2, y2), label, confidence))
    return detections


def detect_multiscale(
    model: DetectorModel,
    frame: ImageArray,
    frame_index: int,
    image_sizes: Sequence[int],
    min_confidence: float,
    iou_threshold: float,
    device: str,
) -> list[Detection]:
    """Detect players and the ball at several resolutions and merge the results.

    Args:
        model: A detector, normally ``YoloDetector``.
        frame: BGR frame, shape (H, W, 3), uint8.
        frame_index: 0-based frame number.
        image_sizes: Model input sizes to run, pixels (long side), e.g. (640, 1280).
            Empty means no detections.
        min_confidence: Drop detections below this confidence, in [0, 1].
        iou_threshold: Duplicate threshold passed to ``merge_nms``.
        device: Torch device name from ``best_device``.

    Returns:
        Merged detections, highest confidence first.
    """
    classes = list(CLASS_TO_LABEL)
    detections: list[Detection] = []
    for size in image_sizes:
        rows = model.predict_boxes(
            frame, image_size=size, min_confidence=min_confidence, classes=classes, device=device
        )
        detections.extend(to_detections(rows, frame_index))
    return merge_nms(detections, iou_threshold)

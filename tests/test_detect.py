"""Tests for court_map.detect, using a fake model in place of YOLO."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from court_map.detect import (
    COCO_PERSON_CLASS,
    COCO_SPORTS_BALL_CLASS,
    EBARD_CLASS_MAP,
    HOOP_CLASS,
    REFEREE_CLASS,
    Detection,
    ImageArray,
    OnnxDetector,
    TiledBallDetector,
    best_device,
    decode_yolo_rows,
    detect_multiscale,
    iou,
    letterbox,
    merge_nms,
    tile_boxes,
    to_detections,
)

COCO_CAR_CLASS = 2
EBARD_MODEL = Path(__file__).resolve().parents[1] / "models" / "BODD_yolov8n_0001.onnx"


def _rows(rows: list[tuple[float, float, float, float, float, int]]) -> NDArray[np.float32]:
    """Rows of (x1, y1, x2, y2, confidence, class_id)."""
    return np.array(rows, dtype=np.float32).reshape(-1, 6)


@dataclass
class FakeModel:
    """Returns preset rows per input size and records each call."""

    rows_by_size: dict[int, NDArray[np.float32]]
    calls: list[dict[str, object]] = field(default_factory=list)

    def predict_boxes(
        self, frame: ImageArray, *, image_size: int, min_confidence: float, classes: list[int], device: str
    ) -> NDArray[np.float32]:
        self.calls.append(
            {"image_size": image_size, "min_confidence": min_confidence, "classes": classes, "device": device}
        )
        return self.rows_by_size[image_size]


FRAME = np.zeros((720, 1280, 3), dtype=np.uint8)


def _player(box: tuple[float, float, float, float], confidence: float) -> Detection:
    return Detection(frame_index=0, box=box, label="player", confidence=confidence)


def test_iou_identical_rows() -> None:
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)


def test_iou_half_overlap() -> None:
    # Intersection 50, union 150.
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_iou_disjoint_and_touching() -> None:
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (10, 0, 20, 10)) == 0.0


def test_iou_zero_area_rows() -> None:
    assert iou((5, 5, 5, 5), (5, 5, 5, 5)) == 0.0


def test_merge_nms_drops_lower_confidence_duplicate() -> None:
    strong, weak = _player((0, 0, 10, 10), 0.9), _player((1, 0, 11, 10), 0.6)
    assert merge_nms([weak, strong], iou_threshold=0.5) == [strong]


def test_merge_nms_keeps_separate_players() -> None:
    first, second = _player((0, 0, 10, 10), 0.9), _player((50, 0, 60, 10), 0.8)
    assert merge_nms([second, first], iou_threshold=0.5) == [first, second]


def test_merge_nms_does_not_merge_across_labels() -> None:
    player = _player((0, 0, 10, 10), 0.9)
    ball = Detection(0, (0, 0, 10, 10), "ball", 0.5)
    assert merge_nms([player, ball], iou_threshold=0.5) == [player, ball]


def test_merge_nms_empty() -> None:
    assert merge_nms([], iou_threshold=0.5) == []


def test_merge_nms_threshold_one_keeps_everything() -> None:
    first, second = _player((0, 0, 10, 10), 0.9), _player((0, 0, 10, 10), 0.8)
    assert merge_nms([first, second], iou_threshold=1.0) == [first, second]


def test_to_detections_maps_classes_and_drops_others() -> None:
    rows = _rows(
        [
            (1, 2, 3, 4, 0.9, COCO_PERSON_CLASS),
            (5, 6, 7, 8, 0.7, COCO_SPORTS_BALL_CLASS),
            (0, 0, 9, 9, 0.99, COCO_CAR_CLASS),
        ]
    )
    detections = to_detections(rows, frame_index=3)
    assert [(d.label, d.box, d.frame_index) for d in detections] == [
        ("player", (1.0, 2.0, 3.0, 4.0), 3),
        ("ball", (5.0, 6.0, 7.0, 8.0), 3),
    ]
    assert detections[0].confidence == pytest.approx(0.9)


def test_to_detections_no_rows() -> None:
    assert to_detections(_rows([]), frame_index=0) == []


def test_detect_multiscale_merges_sizes() -> None:
    model = FakeModel(
        {
            640: _rows([(0, 0, 100, 200, 0.8, COCO_PERSON_CLASS)]),
            1280: _rows([(2, 0, 102, 200, 0.9, COCO_PERSON_CLASS), (500, 300, 510, 310, 0.4, COCO_SPORTS_BALL_CLASS)]),
        }
    )
    detections = detect_multiscale(model, FRAME, 0, (640, 1280), 0.25, 0.5, "cpu")
    assert [(d.label, d.box) for d in detections] == [
        ("player", (2.0, 0.0, 102.0, 200.0)),
        ("ball", (500.0, 300.0, 510.0, 310.0)),
    ]


def test_detect_multiscale_passes_settings_to_model() -> None:
    model = FakeModel({640: _rows([])})
    detect_multiscale(model, FRAME, 0, (640,), 0.3, 0.5, "mps")
    assert model.calls == [
        {
            "image_size": 640,
            "min_confidence": 0.3,
            "classes": [COCO_PERSON_CLASS, COCO_SPORTS_BALL_CLASS, REFEREE_CLASS, HOOP_CLASS],
            "device": "mps",
        }
    ]


def test_detect_multiscale_no_sizes() -> None:
    model = FakeModel({})
    assert detect_multiscale(model, FRAME, 0, (), 0.25, 0.5, "cpu") == []
    assert model.calls == []


def test_best_device_is_known_name() -> None:
    assert best_device() in {"mps", "cuda", "cpu"}


def test_letterbox_wide_frame_pads_bottom() -> None:
    frame = np.full((100, 200, 3), 255, dtype=np.uint8)
    canvas, scale = letterbox(frame, 100)
    assert scale == pytest.approx(0.5) and canvas.shape == (100, 100, 3)
    assert (canvas[:50] == 255).all() and (canvas[50:] == 114).all()


def test_letterbox_square_frame_no_padding() -> None:
    canvas, scale = letterbox(np.zeros((50, 50, 3), dtype=np.uint8), 100)
    assert scale == pytest.approx(2.0) and (canvas == 0).all()


def _raw_output(columns: list[tuple[float, ...]]) -> NDArray[np.float32]:
    """Raw YOLOv8 output with 4 E-BARD classes: (cx, cy, w, h, ball, hoop, player, referee) per column."""
    return np.array(columns, dtype=np.float32).reshape(-1, 8).T


def test_decode_yolo_rows_converts_to_frame_pixels_and_class_ids() -> None:
    output = _raw_output([(50, 40, 10, 20, 0.8, 0.0, 0.1, 0.0), (10, 10, 4, 4, 0.0, 0.0, 0.0, 0.6)])
    rows = decode_yolo_rows(output, 0.5, EBARD_CLASS_MAP, 0.25)
    assert rows.shape == (2, 6)
    assert rows[0] == pytest.approx([90, 60, 110, 100, 0.8, COCO_SPORTS_BALL_CLASS])
    assert rows[1][4:] == pytest.approx([0.6, REFEREE_CLASS])


def test_decode_yolo_rows_drops_low_scores_and_unmapped_classes() -> None:
    output = _raw_output([(5, 5, 2, 2, 0, 0, 0.24, 0), (5, 5, 2, 2, 0, 0, 0.25, 0), (5, 5, 2, 2, 0, 0.99, 0, 0)])
    without_hoop = {0: COCO_SPORTS_BALL_CLASS, 2: COCO_PERSON_CLASS, 3: REFEREE_CLASS}
    rows = decode_yolo_rows(output, 1.0, without_hoop, 0.25)
    assert rows[:, 4:].tolist() == [[pytest.approx(0.25), COCO_PERSON_CLASS]]


def test_decode_yolo_rows_maps_hoop() -> None:
    rows = decode_yolo_rows(_raw_output([(5, 5, 2, 2, 0, 0.9, 0, 0)]), 1.0, EBARD_CLASS_MAP, 0.25)
    assert rows[:, 5].tolist() == [HOOP_CLASS]


def test_decode_yolo_rows_empty_output() -> None:
    assert decode_yolo_rows(np.zeros((8, 0), dtype=np.float32), 1.0, EBARD_CLASS_MAP, 0.25).shape == (0, 6)


def test_to_detections_referee_label() -> None:
    [referee] = to_detections(_rows([(0, 0, 1, 1, 0.9, REFEREE_CLASS)]), 3)
    assert referee.label == "referee"


@pytest.mark.skipif(not EBARD_MODEL.exists(), reason="E-BARD ONNX model not downloaded (models/ is git-ignored)")
def test_onnx_detector_runs_on_blank_frame() -> None:
    rows = OnnxDetector(EBARD_MODEL).predict_boxes(
        np.zeros((360, 640, 3), dtype=np.uint8), image_size=704, min_confidence=0.25, classes=[0, 32], device="cpu"
    )
    assert rows.shape[1] == 6 and set(rows[:, 5].tolist()) <= {0.0, 32.0}


def test_tile_boxes_cover_frame_with_overlap() -> None:
    tiles = tile_boxes(1080, 1920, 3, 2, 0.15)
    assert len(tiles) == 6
    assert tiles[0][:2] == (0, 0)
    assert max(t[2] for t in tiles) == 1920
    assert max(t[3] for t in tiles) == 1080
    assert tiles[1][0] < tiles[0][2]  # neighbours overlap


def test_tile_boxes_single_tile_is_whole_frame() -> None:
    assert tile_boxes(1080, 1920, 1, 1, 0.15) == [(0, 0, 1920, 1080)]


def test_tile_boxes_no_overlap_splits_evenly() -> None:
    assert tile_boxes(100, 200, 2, 1, 0.0) == [(0, 0, 100, 100), (100, 0, 200, 100)]


@dataclass
class TileModel:
    """Returns a full-frame player, and a ball at (10, 10) in every tile."""

    shapes: list[tuple[int, ...]] = field(default_factory=list)

    def predict_boxes(
        self, frame: ImageArray, *, image_size: int, min_confidence: float, classes: list[int], device: str
    ) -> NDArray[np.float32]:
        self.shapes.append(frame.shape)
        if classes == [COCO_SPORTS_BALL_CLASS]:
            return _rows([(10, 10, 20, 20, 0.9, COCO_SPORTS_BALL_CLASS)])
        return _rows([(0, 0, 50, 100, 0.8, COCO_PERSON_CLASS)])


def test_tiled_ball_detector_shifts_tile_balls_to_frame_pixels() -> None:
    model = TileModel()
    rows = TiledBallDetector(model, 2, 1, 0.0).predict_boxes(
        np.zeros((100, 200, 3), dtype=np.uint8),
        image_size=704,
        min_confidence=0.1,
        classes=[COCO_PERSON_CLASS, COCO_SPORTS_BALL_CLASS],
        device="cpu",
    )
    assert rows[:, 5].tolist() == [COCO_PERSON_CLASS, COCO_SPORTS_BALL_CLASS, COCO_SPORTS_BALL_CLASS]
    assert rows[1:, 0].tolist() == [10, 110]
    assert model.shapes == [(100, 200, 3), (100, 100, 3), (100, 100, 3)]


def test_tiled_ball_detector_skips_tiles_without_ball_class() -> None:
    model = TileModel()
    rows = TiledBallDetector(model).predict_boxes(
        FRAME, image_size=704, min_confidence=0.1, classes=[COCO_PERSON_CLASS], device="cpu"
    )
    assert len(rows) == 1
    assert len(model.shapes) == 1

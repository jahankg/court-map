"""Tests for the command line (court_map.__main__), without running YOLO."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from court_map.__main__ import EXIT_FAILED, build_parser, describe_done, describe_failure, main, settings_for_weights
from court_map.detect import EBARD_INPUT_PX
from court_map.geometry import TooFewPoints
from court_map.pipeline import PipelineDone, PipelineSettings


def test_parser_run_arguments() -> None:
    args = build_parser().parse_args(["run", "clip.mp4", "--landmarks", "l.json", "--out-dir", "out"])
    assert (args.command, args.clip, args.landmarks, args.out_dir) == (
        "run",
        Path("clip.mp4"),
        Path("l.json"),
        Path("out"),
    )
    assert args.weights == "yolo11m.pt"


def test_settings_for_onnx_fixed_size_and_no_team_cutoff() -> None:
    settings = settings_for_weights("models/BODD_yolov8n_0001.onnx", ((0.0, 0.0, 1.0, 1.0),))
    assert settings.image_sizes == (EBARD_INPUT_PX,) and settings.team_max_distance == math.inf
    assert settings.ignore_regions == ((0.0, 0.0, 1.0, 1.0),)
    assert settings.min_confidence == 0.15 and settings.ball_min_confidence == 0.25


def test_settings_for_yolo_keeps_defaults() -> None:
    settings = settings_for_weights("yolo11m.pt", ())
    assert settings == PipelineSettings(weights="yolo11m.pt")


def test_parser_ignore_regions_repeatable() -> None:
    base = ["run", "c.mp4", "--landmarks", "l.json", "--out-dir", "o"]
    args = build_parser().parse_args(
        [*base, "--ignore-region", "1", "2", "3", "4", "--ignore-region", "5", "6", "7", "8"]
    )
    assert args.ignore_region == [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
    assert build_parser().parse_args(base).ignore_region == []


def test_parser_annotate_defaults_to_frame_zero() -> None:
    args = build_parser().parse_args(["annotate", "clip.mp4", "--half", "left", "--out", "l.json"])
    assert (args.half, args.frame) == ("left", 0)


def test_parser_rejects_bad_half() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["annotate", "clip.mp4", "--half", "middle", "--out", "l.json"])


def test_describe_failure_names_the_variant() -> None:
    assert describe_failure(TooFewPoints(count=3, required=4)) == "failed: TooFewPoints(count=3, required=4)"


def test_parser_jersey_numbers_flag() -> None:
    base = ["run", "c.mp4", "--landmarks", "l.json", "--out-dir", "o"]
    assert build_parser().parse_args([*base, "--jersey-numbers"]).jersey_numbers
    assert not build_parser().parse_args(base).jersey_numbers


def test_describe_done_lists_outputs_and_counts() -> None:
    text = describe_done(
        PipelineDone(Path("o/m.mp4"), Path("o/d.mp4"), Path("o/p.csv"), Path("o/e.csv"), 100, 3, 80, 95, 2, 1)
    )
    assert "o/m.mp4" in text and "o/d.mp4" in text and "o/p.csv" in text and "o/e.csv" in text and "held: 3" in text
    assert "ball detected: 80" in text and "ball drawn: 95" in text and "passes: 2" in text and "shots: 1" in text


def test_main_missing_landmarks_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["run", "clip.mp4", "--landmarks", str(tmp_path / "none.json"), "--out-dir", str(tmp_path)])
    assert code == EXIT_FAILED
    assert "LandmarksFileNotFound" in capsys.readouterr().out


def test_parser_team_names() -> None:
    base = ["run", "c.mp4", "--landmarks", "l.json", "--out-dir", "o"]
    assert build_parser().parse_args([*base, "--team-names", "Spurs", "Heat"]).team_names == ["Spurs", "Heat"]
    assert build_parser().parse_args(base).team_names is None

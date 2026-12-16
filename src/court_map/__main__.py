"""Command-line entry point.

python -m court_map annotate CLIP --half left --out landmarks.json [--frame 0]
python -m court_map run CLIP --landmarks landmarks.json --out-dir out/
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from court_map.annotate import AnnotationSaved, LandmarkSet, load_landmarks, run_click_tool
from court_map.detect import (
    DEFAULT_WEIGHTS,
    EBARD_INPUT_PX,
    Box,
    DetectorModel,
    OnnxDetector,
    TiledBallDetector,
    YoloDetector,
    best_device,
)
from court_map.jerseys import EasyOcrReader, NoNumberReader
from court_map.pipeline import PipelineDone, PipelineSettings, run

EXIT_OK: int = 0
EXIT_FAILED: int = 1


EBARD_MIN_CONFIDENCE = 0.15  # E-BARD players half-hidden by another player score 0.15-0.25


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for both subcommands.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(prog="court_map", description="Broadcast basketball clip to a top-down court map.")
    commands = parser.add_subparsers(dest="command", required=True)
    annotate = commands.add_parser("annotate", help="click court landmarks on one frame")
    annotate.add_argument("clip", type=Path)
    annotate.add_argument("--half", choices=("left", "right"), required=True, help="court half in view")
    annotate.add_argument("--out", type=Path, required=True, help="landmark JSON to write")
    annotate.add_argument("--frame", type=int, default=0, help="0-based frame to annotate (tracking starts here)")
    run_command = commands.add_parser("run", help="process a clip into court_map.mp4 and positions.csv")
    run_command.add_argument("clip", type=Path)
    run_command.add_argument("--landmarks", type=Path, required=True)
    run_command.add_argument("--out-dir", type=Path, required=True)
    run_command.add_argument(
        "--weights",
        default=DEFAULT_WEIGHTS,
        help="YOLO weights or model name, or a .onnx export such as the E-BARD basketball model",
    )
    run_command.add_argument(
        "--ignore-region",
        nargs=4,
        type=float,
        action="append",
        default=[],
        metavar=("X1", "Y1", "X2", "Y2"),
        help="screen area to leave out of camera tracking, e.g. the score bar (pixels; repeatable)",
    )
    run_command.add_argument(
        "--jersey-numbers",
        action="store_true",
        help="read jersey numbers with EasyOCR to re-link players after occlusion and label players (slower)",
    )
    run_command.add_argument(
        "--team-names",
        nargs=2,
        metavar=("DARKER_TEAM", "LIGHTER_TEAM"),
        help="names for the map legend; the team in the darker jerseys comes first",
    )
    return parser


def describe_failure(failure: object) -> str:
    """Describe a failure variant for the terminal.

    Args:
        failure: Any failure dataclass from this package.

    Returns:
        The variant name followed by its fields, e.g. "TooFewPoints(count=3, required=4)".
    """
    return f"failed: {failure!r}"


def describe_done(done: PipelineDone) -> str:
    """Summarize a finished run.

    Args:
        done: The run's result.

    Returns:
        Multi-line summary with output paths and counts.
    """
    return (
        f"map video:     {done.video_path}\n"
        f"demo video:    {done.demo_path}\n"
        f"positions csv: {done.csv_path}\n"
        f"events csv:    {done.events_path}\n"
        f"frames: {done.frame_count}, homography held: {done.held_frames}, "
        f"ball detected: {done.ball_frames}, ball drawn: {done.drawn_ball_frames}, "
        f"passes: {done.pass_count}, shots: {done.shot_count}"
    )


def settings_for_weights(weights: str, ignore_regions: tuple[Box, ...]) -> PipelineSettings:
    """Choose pipeline settings that suit the detector named by --weights.

    A .onnx export (E-BARD) has a fixed input size and labels referees
    itself, so every "player" belongs to a team: the color cutoff that keeps
    referees teamless with COCO models is removed, because it also rejects
    players whose jersey color varies with lighting. Its player boxes are
    accepted down to 0.15: players half-hidden behind another score 0.15-0.25.
    Balls keep the 0.25 cutoff, since low-scoring "balls" are heads and hands.

    Args:
        weights: The --weights value.
        ignore_regions: Screen areas left out of camera tracking, (x1, y1, x2, y2) pixels.

    Returns:
        The settings for the run.
    """
    if weights.endswith(".onnx"):
        return PipelineSettings(
            weights=weights,
            image_sizes=(EBARD_INPUT_PX,),
            team_max_distance=math.inf,
            ignore_regions=ignore_regions,
            min_confidence=EBARD_MIN_CONFIDENCE,
        )
    return PipelineSettings(weights=weights, ignore_regions=ignore_regions)


def build_detector(weights: str) -> DetectorModel:
    """Load the detector named by --weights.

    Args:
        weights: A .onnx export (run by OpenCV, with zoomed tiles for the small ball) or YOLO weights /
            model name (run by ultralytics).

    Returns:
        The detector.

    Raises:
        Loading errors from OpenCV or ultralytics propagate (missing file, failed download).
    """
    return TiledBallDetector(OnnxDetector(Path(weights))) if weights.endswith(".onnx") else YoloDetector(weights)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv: Arguments without the program name; None reads sys.argv.

    Returns:
        Process exit code: 0 on success, 1 on a reported failure.
    """
    args = build_parser().parse_args(argv)
    if args.command == "annotate":
        saved = run_click_tool(args.clip, args.frame, args.half, args.out)
        print(
            f"saved {saved.point_count} points to {saved.path}"
            if isinstance(saved, AnnotationSaved)
            else describe_failure(saved)
        )
        return EXIT_OK if isinstance(saved, AnnotationSaved) else EXIT_FAILED
    landmarks = load_landmarks(args.landmarks)
    if not isinstance(landmarks, LandmarkSet):
        print(describe_failure(landmarks))
        return EXIT_FAILED
    settings = settings_for_weights(args.weights, tuple(tuple(r) for r in args.ignore_region))
    if args.team_names is not None:
        settings = replace(
            settings, render=replace(settings.render, team_names=(args.team_names[0], args.team_names[1]))
        )
    result = run(
        args.clip,
        landmarks,
        args.out_dir,
        build_detector(args.weights),
        best_device(),
        settings,
        EasyOcrReader() if args.jersey_numbers else NoNumberReader(),
    )
    print(describe_done(result) if isinstance(result, PipelineDone) else describe_failure(result))
    return EXIT_OK if isinstance(result, PipelineDone) else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())

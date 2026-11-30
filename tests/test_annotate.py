"""Tests for court_map.annotate: the landmark file format and the click-session logic."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from court_map.annotate import (
    ClickSession,
    InvalidLandmarksFile,
    LandmarkSet,
    LandmarksFileNotFound,
    UnknownLandmark,
    apply_click,
    apply_skip,
    apply_undo,
    half_prompts,
    landmarks_to_json,
    load_landmarks,
    parse_landmarks,
)

SAMPLE = LandmarkSet(
    frame_index=3,
    names=("left_free_throw_near", "left_free_throw_far"),
    pixels=((100.0, 200.0), (300.5, 210.0)),
)


def test_json_round_trip() -> None:
    assert parse_landmarks(landmarks_to_json(SAMPLE)) == SAMPLE


def test_landmark_arrays() -> None:
    assert SAMPLE.pixel_array().tolist() == [[100.0, 200.0], [300.5, 210.0]]
    assert SAMPLE.court_array().tolist() == [[19.0, 17.0], [19.0, 33.0]]


def test_empty_landmark_arrays_have_two_columns() -> None:
    empty = LandmarkSet(0, (), ())
    assert empty.pixel_array().shape == (0, 2) and empty.court_array().shape == (0, 2)


def test_parse_accepts_integer_pixels() -> None:
    text = json.dumps({"frame_index": 0, "points": [{"name": "left_free_throw_near", "pixel": [1, 2]}]})
    assert parse_landmarks(text) == LandmarkSet(0, ("left_free_throw_near",), ((1.0, 2.0),))


def test_parse_empty_points() -> None:
    assert parse_landmarks('{"frame_index": 0, "points": []}') == LandmarkSet(0, (), ())


def test_parse_bad_json() -> None:
    result = parse_landmarks("{not json")
    assert isinstance(result, InvalidLandmarksFile) and "not valid JSON" in result.reason


def test_parse_missing_or_negative_frame_index() -> None:
    assert isinstance(parse_landmarks('{"points": []}'), InvalidLandmarksFile)
    assert isinstance(parse_landmarks('{"frame_index": -1, "points": []}'), InvalidLandmarksFile)
    assert isinstance(parse_landmarks("[]"), InvalidLandmarksFile)


def test_parse_missing_points() -> None:
    assert isinstance(parse_landmarks('{"frame_index": 0}'), InvalidLandmarksFile)


def test_parse_bad_point_shape() -> None:
    text = json.dumps({"frame_index": 0, "points": [{"name": "left_free_throw_near", "pixel": [1]}]})
    assert isinstance(parse_landmarks(text), InvalidLandmarksFile)


def test_parse_non_numeric_pixel() -> None:
    text = json.dumps({"frame_index": 0, "points": [{"name": "left_free_throw_near", "pixel": ["a", 2]}]})
    assert isinstance(parse_landmarks(text), InvalidLandmarksFile)


def test_parse_unknown_name() -> None:
    text = json.dumps({"frame_index": 0, "points": [{"name": "left_logo", "pixel": [1, 2]}]})
    assert parse_landmarks(text) == UnknownLandmark("left_logo")


def test_load_landmarks_file(tmp_path: Path) -> None:
    path = tmp_path / "landmarks.json"
    path.write_text(landmarks_to_json(SAMPLE))
    assert load_landmarks(path) == SAMPLE


def test_load_landmarks_missing(tmp_path: Path) -> None:
    assert load_landmarks(tmp_path / "nope.json") == LandmarksFileNotFound(tmp_path / "nope.json")


def test_half_prompts() -> None:
    left = half_prompts("left")
    assert len(left) == 14 and all(name.startswith("left_") for name in left)
    assert half_prompts("right")[0].startswith("right_")


def _session() -> ClickSession:
    return ClickSession(frame_index=0, prompts=("a", "b", "c"))


def test_click_records_current_prompt() -> None:
    session = apply_click(_session(), (1.0, 2.0))
    assert (session.position, session.names, session.pixels) == (1, ("a",), ((1.0, 2.0),))


def test_skip_moves_on_without_a_point() -> None:
    session = apply_click(apply_skip(_session()), (5.0, 6.0))
    assert session.names == ("b",) and session.position == 2


def test_click_after_done_is_ignored() -> None:
    session = apply_skip(apply_skip(apply_skip(_session())))
    assert session.is_done()
    assert apply_click(session, (1.0, 1.0)) == session
    assert apply_skip(session) == session


def test_undo_click() -> None:
    session = apply_undo(apply_click(_session(), (1.0, 2.0)))
    assert session == _session()


def test_undo_skip_keeps_earlier_click() -> None:
    clicked = apply_click(_session(), (1.0, 2.0))
    assert apply_undo(apply_skip(clicked)) == clicked


def test_undo_with_nothing_to_undo() -> None:
    assert apply_undo(_session()) == _session()


def test_prompt_text() -> None:
    assert "click a" in _session().current_prompt()
    done = apply_skip(apply_skip(apply_skip(_session())))
    assert done.current_prompt().startswith("done (0 points)")


def test_pixel_array_matches_click_order() -> None:
    session = apply_click(apply_click(_session(), (1.0, 2.0)), (3.0, 4.0))
    landmarks = LandmarkSet(0, session.names, session.pixels)
    assert np.array_equal(landmarks.pixel_array(), [[1.0, 2.0], [3.0, 4.0]])

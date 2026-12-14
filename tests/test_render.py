"""Tests for court_map.render."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from court_map.detect import ImageArray
from court_map.passes import CourtPlayer, Pass, Shot
from court_map.render import (
    LEGEND_BASELINE_PX,
    LEGEND_DOT_RAISE_PX,
    LEGEND_LEFT_PX,
    THREE_POINT_ARC_HALF_ANGLE_DEG,
    THREE_POINT_CORNER_END_FT,
    RenderSettings,
    canvas_size,
    court_to_canvas,
    draw_court,
    draw_frame,
    draw_overlay,
    fit_width,
    player_color,
    smooth_path,
    stack_frames,
)

SETTINGS = RenderSettings(
    px_per_ft=10,
    player_radius_px=11,
    ball_radius_px=6,
    number_font_scale=0.4,
    line_thickness_px=2,
    label_font_scale=0.5,
)
COURT = draw_court(SETTINGS)


def _pixel(image: np.ndarray, point: tuple[int, int]) -> tuple[int, int, int]:
    b, g, r = image[point[1], point[0]]
    return int(b), int(g), int(r)


def test_canvas_size_default() -> None:
    assert canvas_size(SETTINGS) == (1000, 560)


def test_canvas_size_no_margin() -> None:
    assert canvas_size(RenderSettings(px_per_ft=1, margin_ft=0.0)) == (94, 50)


def test_court_to_canvas_corners() -> None:
    assert court_to_canvas((0.0, 0.0), SETTINGS) == (30, 530)  # near sideline at the bottom
    assert court_to_canvas((94.0, 50.0), SETTINGS) == (970, 30)


def test_court_to_canvas_outside_court() -> None:
    assert court_to_canvas((-3.0, 53.0), SETTINGS) == (0, 0)


def test_three_point_geometry_matches_nba() -> None:
    # The arc meets the corner line 22 ft from the basket, about 14.2 ft from the baseline.
    assert THREE_POINT_CORNER_END_FT == pytest.approx(14.2, abs=0.05)
    assert THREE_POINT_ARC_HALF_ANGLE_DEG == pytest.approx(67.9, abs=0.1)


def test_draw_court_shape_and_floor() -> None:
    assert COURT.shape == (560, 1000, 3) and COURT.dtype == np.uint8
    assert _pixel(COURT, (5, 5)) == SETTINGS.floor_color


def test_draw_court_lines_at_known_points() -> None:
    white = SETTINGS.line_color
    assert _pixel(COURT, court_to_canvas((20.0, 0.0), SETTINGS)) == white  # sideline
    assert _pixel(COURT, court_to_canvas((47.0, 10.0), SETTINGS)) == white  # half-court line
    assert _pixel(COURT, court_to_canvas((19.0, 20.0), SETTINGS)) == white  # left free-throw line
    assert _pixel(COURT, court_to_canvas((75.0, 20.0), SETTINGS)) == white  # right free-throw line
    assert _pixel(COURT, court_to_canvas((29.0, 25.0), SETTINGS)) == white  # left top of the arc
    assert _pixel(COURT, court_to_canvas((65.0, 25.0), SETTINGS)) == white  # right top of the arc
    assert _pixel(COURT, court_to_canvas((10.0, 3.0), SETTINGS)) == white  # corner three


def test_player_color_by_team() -> None:
    assert player_color(CourtPlayer((0, 0), 0), SETTINGS) == SETTINGS.team_colors[0]
    assert player_color(CourtPlayer((0, 0), 1), SETTINGS) == SETTINGS.team_colors[1]
    assert player_color(CourtPlayer((0, 0), None), SETTINGS) == SETTINGS.no_team_color


def test_draw_frame_players_and_ball() -> None:
    players = [CourtPlayer((40.0, 10.0), 0), CourtPlayer((60.0, 40.0), 1), CourtPlayer((30.0, 40.0), None)]
    image = draw_frame(COURT, players, [(35.0, 30.0), (36.0, 30.0)], [], SETTINGS)
    assert _pixel(image, court_to_canvas((40.0, 10.0), SETTINGS)) == SETTINGS.team_colors[0]
    assert _pixel(image, court_to_canvas((60.0, 40.0), SETTINGS)) == SETTINGS.team_colors[1]
    assert _pixel(image, court_to_canvas((30.0, 40.0), SETTINGS)) == SETTINGS.no_team_color
    assert _pixel(image, court_to_canvas((36.0, 30.0), SETTINGS)) == SETTINGS.ball_color


def test_draw_frame_pass_arrow() -> None:
    arrow = Pass(0, 5, 0, (10.0, 35.0), (40.0, 35.0))
    image = draw_frame(COURT, [], [], [arrow], SETTINGS)
    assert _pixel(image, court_to_canvas((25.0, 35.0), SETTINGS)) == SETTINGS.pass_color


def test_draw_frame_pass_arrow_tip_outside_receiver_dot() -> None:
    arrow = Pass(0, 5, 0, (10.0, 35.0), (40.0, 35.0))
    image = draw_frame(COURT, [CourtPlayer((40.0, 35.0), 1)], [], [arrow], SETTINGS)
    x, y = court_to_canvas((40.0, 35.0), SETTINGS)
    assert _pixel(image, (x - SETTINGS.player_radius_px - 5, y)) == SETTINGS.pass_color


def test_draw_frame_skips_pass_shorter_than_dot() -> None:
    arrow = Pass(0, 1, 0, (10.0, 35.0), (10.5, 35.0))
    assert np.array_equal(draw_frame(COURT, [], [], [arrow], SETTINGS), COURT)


def test_draw_frame_empty_inputs_match_court() -> None:
    assert np.array_equal(draw_frame(COURT, [], [], [], SETTINGS), COURT)


def test_draw_frame_does_not_modify_court() -> None:
    before = COURT.copy()
    draw_frame(COURT, [CourtPlayer((40.0, 10.0), 0)], [(1.0, 1.0)], [], SETTINGS)
    assert np.array_equal(COURT, before)


def test_draw_overlay_boxes_in_team_and_ball_colors() -> None:
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    players = [CourtPlayer((0, 0), 0), CourtPlayer((0, 0), None)]
    out = draw_overlay(frame, players, [(10, 10, 50, 90), (100, 10, 140, 90)], [(160, 40, 170, 50)], SETTINGS)
    assert tuple(out[10, 30]) == SETTINGS.team_colors[0]
    assert tuple(out[10, 120]) == SETTINGS.no_team_color
    assert tuple(out[40, 165]) == SETTINGS.ball_color
    assert not frame.any()  # input untouched


def test_draw_overlay_nothing_to_draw() -> None:
    frame = np.full((20, 20, 3), 7, dtype=np.uint8)
    assert (draw_overlay(frame, [], [], [], SETTINGS) == frame).all()


def test_fit_width_keeps_aspect_with_even_height() -> None:
    assert fit_width(np.zeros((1080, 1920, 3), dtype=np.uint8), 960).shape == (540, 960, 3)
    assert fit_width(np.zeros((560, 1000, 3), dtype=np.uint8), 960).shape == (538, 960, 3)  # 537.6 -> 538
    assert fit_width(np.zeros((101, 100, 3), dtype=np.uint8), 100).shape == (100, 100, 3)  # odd 101 -> even 100


def test_stack_frames_puts_top_above_bottom() -> None:
    top = np.full((100, 200, 3), 255, dtype=np.uint8)
    bottom = np.zeros((50, 100, 3), dtype=np.uint8)
    stacked = stack_frames(top, bottom, 100)
    assert stacked.shape == (100, 100, 3)
    assert (stacked[:50] == 255).all() and (stacked[50:] == 0).all()


def test_draw_frame_shot_arrow_in_shot_color() -> None:
    shot = Shot(0, 10, 0, (60.0, 25.0), (88.75, 25.0))
    image = draw_frame(COURT, [], [], [shot], SETTINGS)
    x, y = court_to_canvas((70.0, 25.0), SETTINGS)
    assert tuple(image[y, x]) == SETTINGS.shot_color


def test_draw_frame_labels_pass_and_shot() -> None:
    def label_pixels(color: tuple[int, int, int], event: Pass | Shot, drawn: bool = True) -> int:
        image = draw_frame(COURT, [], [], [event] if drawn else [], SETTINGS)
        start, end = court_to_canvas(event.from_ft, SETTINGS), court_to_canvas(event.to_ft, SETTINGS)
        mid_x, mid_y = (start[0] + end[0]) // 2, (start[1] + end[1]) // 2
        region = image[mid_y - 25 : mid_y - 2, mid_x + 4 : mid_x + 60]  # just above the arrow, where the text sits
        return int((region == color).all(axis=2).sum())

    a_pass, a_shot = Pass(0, 10, 0, (20.0, 25.0), (60.0, 25.0)), Shot(0, 10, 0, (40.0, 25.0), (88.75, 25.0))
    assert label_pixels(SETTINGS.pass_color, a_pass) > 5 and label_pixels(SETTINGS.pass_color, a_pass, False) == 0
    assert label_pixels(SETTINGS.shot_color, a_shot) > 5 and label_pixels(SETTINGS.shot_color, a_shot, False) == 0


def _changed(a: ImageArray, b: ImageArray) -> int:
    return int((a != b).any(axis=2).sum())


def test_draw_frame_number_changes_the_dot_only_inside_it() -> None:
    players = [CourtPlayer((40.0, 10.0), 1)]
    plain = draw_frame(COURT, players, [], [], SETTINGS)
    numbered = draw_frame(COURT, players, [], [], SETTINGS, [34])
    assert _changed(plain, numbered) > 5
    _, y = court_to_canvas((40.0, 10.0), SETTINGS)
    diff = (plain != numbered).any(axis=2)
    assert not diff[: y - SETTINGS.player_radius_px, :].any() and not diff[y + SETTINGS.player_radius_px + 1 :, :].any()


def test_draw_frame_unknown_or_missing_numbers_draw_nothing() -> None:
    players = [CourtPlayer((40.0, 10.0), 1), CourtPlayer((60.0, 10.0), 0)]
    plain = draw_frame(COURT, players, [], [], SETTINGS)
    assert np.array_equal(draw_frame(COURT, players, [], [], SETTINGS, [None]), plain)
    assert np.array_equal(draw_frame(COURT, players, [], [], SETTINGS, []), plain)


def test_draw_frame_hidden_player_is_a_hollow_ring() -> None:
    image = draw_frame(COURT, [], [], [], SETTINGS, hidden=[CourtPlayer((40.0, 10.0), 1)])
    x, y = court_to_canvas((40.0, 10.0), SETTINGS)
    assert _pixel(image, (x, y)) == _pixel(COURT, (x, y))  # the middle is empty
    assert any(_pixel(image, (x + dx, y)) == SETTINGS.team_colors[1] for dx in range(5, SETTINGS.player_radius_px + 2))


def test_draw_court_fills_the_lane_and_draws_the_legend_only_when_named() -> None:
    assert _pixel(COURT, court_to_canvas((8.0, 25.0), SETTINGS)) == SETTINGS.lane_color
    named = replace(SETTINGS, team_names=("Spurs", "Heat"))
    legend = draw_court(named)
    assert _changed(legend, draw_court(SETTINGS)) > 50
    assert _pixel(legend, (LEGEND_LEFT_PX, LEGEND_BASELINE_PX - LEGEND_DOT_RAISE_PX)) == named.team_colors[0]


def test_draw_overlay_number_tag_above_the_box() -> None:
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    plain = draw_overlay(frame, [CourtPlayer((0, 0), 1)], [(100, 100, 150, 190)], [], SETTINGS)
    tagged = draw_overlay(frame, [CourtPlayer((0, 0), 1)], [(100, 100, 150, 190)], [], SETTINGS, [34])
    diff = (plain != tagged).any(axis=2)
    assert diff.sum() > 50
    assert diff[:, :].nonzero()[0].max() <= 100  # nothing below the box's top edge


def test_draw_frame_held_ball_sits_on_the_rim_and_leaves_the_dot_visible() -> None:
    player = CourtPlayer((40.0, 10.0), 1)
    image = draw_frame(COURT, [player], [(40.0, 10.0)], [], SETTINGS, [34])
    x, y = court_to_canvas((40.0, 10.0), SETTINGS)
    reach = SETTINGS.player_radius_px
    assert _pixel(image, (x + reach, y - reach)) == SETTINGS.ball_color  # ball on the rim
    assert _pixel(image, (x - 6, y + 6)) == pytest.approx(SETTINGS.team_colors[1], abs=6)  # dot still visible
    free = draw_frame(COURT, [player], [(60.0, 30.0)], [], SETTINGS)
    fx, fy = court_to_canvas((60.0, 30.0), SETTINGS)
    assert _pixel(free, (fx, fy)) == SETTINGS.ball_color  # a free ball stays where it is


def test_draw_frame_player_trail_drawn_in_team_color_under_the_dot() -> None:
    player = CourtPlayer((40.0, 30.0), 1)
    trail = [(30.0, 30.0), (35.0, 30.0), (40.0, 30.0)]
    image = draw_frame(COURT, [player], [], [], SETTINGS, player_trails_ft=[trail])
    assert _pixel(image, court_to_canvas((38.0, 30.0), SETTINGS)) == SETTINGS.team_colors[1]
    plain = draw_frame(COURT, [player], [], [], SETTINGS)
    assert _changed(image, plain) > 20
    one_point = draw_frame(COURT, [player], [], [], SETTINGS, player_trails_ft=[[(40.0, 30.0)]])
    assert np.array_equal(one_point, plain) and np.array_equal(
        draw_frame(COURT, [player], [], [], SETTINGS, player_trails_ft=[]), plain
    )


def test_smooth_path_keeps_ends_and_rounds_a_spike() -> None:
    path = [(0, 0), (10, 0), (20, 30), (30, 0), (40, 0)]
    smoothed = smooth_path(path, 3)
    assert smoothed[0] == (0, 0) and smoothed[-1] == (40, 0)
    assert smoothed[2] == (20, 10)  # the spike at (20, 30) is averaged with its neighbours


def test_smooth_path_edge_cases() -> None:
    assert smooth_path([], 5) == []
    assert smooth_path([(3, 4)], 5) == [(3, 4)]
    assert smooth_path([(0, 0), (9, 9)], 5) == [(0, 0), (9, 9)]
    assert smooth_path([(0, 0), (6, 0), (9, 9)], 1) == [(0, 0), (6, 0), (9, 9)]


def test_trail_fades_older_segments_toward_the_floor() -> None:
    player = CourtPlayer(position_ft=(60.0, 30.0), team=0)
    trail = [(30.0 + step, 30.0) for step in range(0, 31, 5)]
    image = draw_frame(COURT, [player], [], [], SETTINGS, player_trails_ft=[trail])
    old_px = court_to_canvas((32.0, 30.0), SETTINGS)
    new_px = court_to_canvas((58.0, 30.0), SETTINGS)
    floor = np.array(SETTINGS.floor_color)
    team = np.array(SETTINGS.team_colors[0])
    assert (
        np.abs(image[old_px[1], old_px[0]].astype(int) - floor).sum()
        < np.abs(image[new_px[1], new_px[0]].astype(int) - floor).sum()
    )
    assert np.abs(image[new_px[1], new_px[0]].astype(int) - team).sum() < 60

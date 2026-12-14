"""Draw the top-down court map: court lines, players by team, ball trail and passes.

Images are BGR uint8. The canvas shows the whole 94 x 50 ft court plus a
margin, as a broadcast viewer sees it: court x runs left to right and the near
(camera-side) sideline, y = 0, is at the bottom.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from court_map.court import (
    BASKET_OFFSET_FT,
    COURT_LENGTH_FT,
    COURT_WIDTH_FT,
    LANE_LENGTH_FT,
    LANE_WIDTH_FT,
    THREE_POINT_CORNER_Y_FT,
    THREE_POINT_RADIUS_FT,
)
from court_map.detect import Box
from court_map.passes import CourtPlayer, CourtPoint, Pass, Shot

ImageArray = NDArray[np.uint8]
Color = tuple[int, int, int]  # BGR

CENTER_CIRCLE_RADIUS_FT: float = 6.0
FREE_THROW_CIRCLE_RADIUS_FT: float = 6.0
RIM_RADIUS_FT: float = 0.75
ARROW_HEAD_PX: float = 16.0
LEGEND_LEFT_PX: int = 28  # team legend, top margin: first dot's x
LEGEND_BASELINE_PX: int = 30
LEGEND_DOT_RADIUS_PX: int = 9
LEGEND_DOT_RAISE_PX: int = 7
LEGEND_TEXT_GAP_PX: int = 18
LEGEND_ENTRY_WIDTH_PX: int = 210
TAG_FONT_SCALE: float = 0.9  # jersey-number tag on the broadcast overlay (OpenCV font scale)
PLAYER_TRAIL_PX: int = 3  # thickness of a player's movement trail
TRAIL_SMOOTHING_POINTS: int = 7  # trail points averaged together when drawing, to round off jitter
TRAIL_OLDEST_STRENGTH: float = 0.2  # share of its team color the oldest trail segment keeps (the rest is floor)
HIDDEN_RING_PX: int = 3  # thickness of the ring that marks an inferred player
BRIGHT_COLOR_LEVEL: float = 140.0  # a dot brighter than this gets a black number, else a white one
LABEL_OFFSET_PX: int = 6  # PASS / SHOT label offset from the arrow midpoint, pixels
# Angle from the basket to where the arc meets the corner-three line, degrees.
THREE_POINT_ARC_HALF_ANGLE_DEG: float = math.degrees(
    math.asin((COURT_WIDTH_FT / 2 - THREE_POINT_CORNER_Y_FT) / THREE_POINT_RADIUS_FT)
)
THREE_POINT_CORNER_END_FT: float = BASKET_OFFSET_FT + THREE_POINT_RADIUS_FT * math.cos(
    math.radians(THREE_POINT_ARC_HALF_ANGLE_DEG)
)


@dataclass(frozen=True)
class RenderSettings:
    """Canvas scale and colors.

    Attributes:
        px_per_ft: Canvas pixels per court foot.
        margin_ft: Space drawn around the court, feet.
        floor_color: Court floor, BGR.
        line_color: Court lines, BGR.
        lane_color: Fill of the two lanes (the paint), BGR.
        team_colors: Team 0 and team 1 dot colors, BGR.
        team_names: Legend names for team 0 and team 1; None draws no legend.
        no_team_color: Dot color for people with no team, BGR.
        ball_color: Ball and trail, BGR.
        pass_color: Pass arrows and labels, BGR.
        shot_color: Shot arrows and labels, BGR.
        label_font_scale: Size of the PASS / SHOT labels (OpenCV font scale).
        player_radius_px: Player dot radius, pixels.
        ball_radius_px: Ball dot radius, pixels.
        number_font_scale: Size of the jersey number inside a dot (OpenCV font scale).
        line_thickness_px: Court line thickness, pixels.
        box_thickness_px: Detection box outline on the broadcast overlay, pixels.
    """

    px_per_ft: int = 14
    margin_ft: float = 3.0
    floor_color: Color = (140, 190, 225)
    line_color: Color = (255, 255, 255)
    lane_color: Color = (105, 150, 205)
    team_colors: tuple[Color, Color] = ((50, 50, 50), (40, 40, 220))
    team_names: tuple[str, str] | None = None
    no_team_color: Color = (130, 130, 130)
    ball_color: Color = (0, 120, 255)
    pass_color: Color = (40, 40, 40)
    shot_color: Color = (30, 30, 230)
    label_font_scale: float = 0.7
    player_radius_px: int = 15
    ball_radius_px: int = 8
    number_font_scale: float = 0.55
    line_thickness_px: int = 3
    box_thickness_px: int = 3


def canvas_size(settings: RenderSettings) -> tuple[int, int]:
    """Return the canvas size in pixels.

    Args:
        settings: Scale and margin.

    Returns:
        (width_px, height_px).
    """
    width = round((COURT_LENGTH_FT + 2 * settings.margin_ft) * settings.px_per_ft)
    height = round((COURT_WIDTH_FT + 2 * settings.margin_ft) * settings.px_per_ft)
    return width, height


def court_to_canvas(point_ft: CourtPoint, settings: RenderSettings) -> tuple[int, int]:
    """Convert a court point to canvas pixels.

    Args:
        point_ft: (x_ft, y_ft); may lie outside the court.
        settings: Scale and margin.

    Returns:
        (x_px, y_px), rounded to the nearest pixel; y = 0 ft is at the bottom.
    """
    return (
        round((point_ft[0] + settings.margin_ft) * settings.px_per_ft),
        round((COURT_WIDTH_FT - point_ft[1] + settings.margin_ft) * settings.px_per_ft),
    )


def _draw_half(image: ImageArray, mirrored: bool, settings: RenderSettings) -> None:
    """Draw one half's lane, free-throw circle, three-point line and rim onto the image.

    Args:
        image: Canvas, modified in place.
        mirrored: False for the left half, True for the right.
        settings: Scale and colors.
    """

    def x(x_ft: float) -> float:
        return COURT_LENGTH_FT - x_ft if mirrored else x_ft

    def point(x_ft: float, y_ft: float) -> tuple[int, int]:
        return court_to_canvas((x(x_ft), y_ft), settings)

    def radius(r_ft: float) -> int:
        return round(r_ft * settings.px_per_ft)

    color, thickness = settings.line_color, settings.line_thickness_px
    lane_top, lane_bottom = (COURT_WIDTH_FT - LANE_WIDTH_FT) / 2, (COURT_WIDTH_FT + LANE_WIDTH_FT) / 2
    cv2.rectangle(image, point(0, lane_top), point(LANE_LENGTH_FT, lane_bottom), settings.lane_color, cv2.FILLED)
    cv2.rectangle(image, point(0, lane_top), point(LANE_LENGTH_FT, lane_bottom), color, thickness)
    cv2.circle(image, point(LANE_LENGTH_FT, COURT_WIDTH_FT / 2), radius(FREE_THROW_CIRCLE_RADIUS_FT), color, thickness)
    for corner_y in (THREE_POINT_CORNER_Y_FT, COURT_WIDTH_FT - THREE_POINT_CORNER_Y_FT):
        cv2.line(image, point(0, corner_y), point(THREE_POINT_CORNER_END_FT, corner_y), color, thickness)
    basket = point(BASKET_OFFSET_FT, COURT_WIDTH_FT / 2)
    arc_center_deg = 180.0 if mirrored else 0.0
    arc = radius(THREE_POINT_RADIUS_FT)
    half = THREE_POINT_ARC_HALF_ANGLE_DEG
    cv2.ellipse(image, basket, (arc, arc), 0, arc_center_deg - half, arc_center_deg + half, color, thickness)
    cv2.circle(image, basket, radius(RIM_RADIUS_FT), color, thickness)


def draw_court(settings: RenderSettings) -> ImageArray:
    """Draw an empty NBA court.

    Args:
        settings: Scale and colors.

    Returns:
        Canvas image, shape (height_px, width_px, 3).
    """
    width, height = canvas_size(settings)
    image = np.full((height, width, 3), settings.floor_color, dtype=np.uint8)
    color, thickness = settings.line_color, settings.line_thickness_px
    cv2.rectangle(
        image,
        court_to_canvas((0, 0), settings),
        court_to_canvas((COURT_LENGTH_FT, COURT_WIDTH_FT), settings),
        color,
        thickness,
    )
    half_court_x = COURT_LENGTH_FT / 2
    cv2.line(
        image,
        court_to_canvas((half_court_x, 0), settings),
        court_to_canvas((half_court_x, COURT_WIDTH_FT), settings),
        color,
        thickness,
    )
    center = court_to_canvas((half_court_x, COURT_WIDTH_FT / 2), settings)
    cv2.circle(image, center, round(CENTER_CIRCLE_RADIUS_FT * settings.px_per_ft), color, thickness)
    _draw_half(image, mirrored=False, settings=settings)
    _draw_half(image, mirrored=True, settings=settings)
    if settings.team_names is not None:
        _draw_legend(image, settings.team_names, settings)
    return image


def _draw_legend(image: ImageArray, names: tuple[str, str], settings: RenderSettings) -> None:
    """Write each team's name next to a dot in its color, in the top margin, modifying the image."""
    x_px, y_px = LEGEND_LEFT_PX, LEGEND_BASELINE_PX
    for team, name in enumerate(names):
        cv2.circle(
            image, (x_px, y_px - LEGEND_DOT_RAISE_PX), LEGEND_DOT_RADIUS_PX, settings.team_colors[team], cv2.FILLED
        )
        cv2.circle(image, (x_px, y_px - LEGEND_DOT_RAISE_PX), LEGEND_DOT_RADIUS_PX, settings.line_color, 1)
        cv2.putText(
            image, name, (x_px + LEGEND_TEXT_GAP_PX, y_px), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2, cv2.LINE_AA
        )
        x_px += LEGEND_ENTRY_WIDTH_PX


def player_color(player: CourtPlayer, settings: RenderSettings) -> Color:
    """Return the dot color for a player.

    Args:
        player: The player.
        settings: Colors.

    Returns:
        The team color, or the no-team color.
    """
    return settings.no_team_color if player.team is None else settings.team_colors[player.team]


def smooth_path(path: Sequence[tuple[int, int]], window: int) -> list[tuple[int, int]]:
    """Average each point with its neighbours, keeping both end points where they are.

    Args:
        path: Canvas points, oldest first.
        window: Points averaged around each one (odd; 1 leaves the path unchanged).

    Returns:
        A path of the same length; the first and last points are unchanged.
    """
    half = window // 2
    smoothed = list(path)
    for index in range(1, len(path) - 1):
        reach = min(half, index, len(path) - 1 - index)
        near = path[index - reach : index + reach + 1]
        smoothed[index] = (round(sum(x for x, _ in near) / len(near)), round(sum(y for _, y in near) / len(near)))
    return smoothed


def _draw_fading_trail(
    image: ImageArray, path: Sequence[tuple[int, int]], color: Color, settings: RenderSettings
) -> None:
    """Draw a smoothed movement trail whose older segments fade into the floor, modifying the image."""
    if len(path) < 2:
        return
    points = smooth_path(path, TRAIL_SMOOTHING_POINTS)
    segments = len(points) - 1
    for index, (older, newer) in enumerate(itertools.pairwise(points)):
        strength = TRAIL_OLDEST_STRENGTH + (1.0 - TRAIL_OLDEST_STRENGTH) * (index + 1) / segments
        faded = tuple(round(f + (c - f) * strength) for f, c in zip(settings.floor_color, color, strict=True))
        cv2.line(image, older, newer, (faded[0], faded[1], faded[2]), PLAYER_TRAIL_PX, cv2.LINE_AA)


def draw_frame(
    court: ImageArray,
    players: Sequence[CourtPlayer],
    ball_trail_ft: Sequence[CourtPoint],
    passes: Sequence[Pass | Shot],
    settings: RenderSettings,
    numbers: Sequence[int | None] = (),
    hidden: Sequence[CourtPlayer] = (),
    player_trails_ft: Sequence[Sequence[CourtPoint]] = (),
) -> ImageArray:
    """Draw one frame of the map on a copy of the empty court.

    Args:
        court: Empty court from ``draw_court``; not modified.
        players: Players this frame.
        ball_trail_ft: Recent ball positions, oldest first; the last is drawn as
            the ball. Empty when the ball has not been seen recently.
        passes: Passes (passer to receiver) and shots (shooter to basket) to draw
            as labelled arrows.
        settings: Scale and colors.
        numbers: Jersey number per player, same order as players; None (or too short) writes none.
        hidden: Players placed without a detection, drawn as hollow rings.
        player_trails_ft: Recent positions per player, same order as players, oldest first; each drawn as a thin line
            in the player's team color under the dots; missing or too-short trails draw nothing.

    Returns:
        A new image with passes, trail, hidden players, players and ball drawn in that order.
    """
    image = court.copy()
    for event in passes:
        start, end = court_to_canvas(event.from_ft, settings), court_to_canvas(event.to_ft, settings)
        length_px = math.dist(start, end)
        if length_px <= settings.player_radius_px:
            continue  # too short to show outside the receiver's dot
        color, label = (settings.shot_color, "SHOT") if isinstance(event, Shot) else (settings.pass_color, "PASS")
        # Stop at the receiver's dot edge so the arrowhead stays visible.
        keep = (length_px - settings.player_radius_px) / length_px
        tip = (round(start[0] + (end[0] - start[0]) * keep), round(start[1] + (end[1] - start[1]) * keep))
        tip_length = min(ARROW_HEAD_PX / (length_px * keep), 1.0)
        cv2.arrowedLine(image, start, tip, color, settings.line_thickness_px, tipLength=tip_length)
        middle = ((start[0] + end[0]) // 2 + LABEL_OFFSET_PX, (start[1] + end[1]) // 2 - LABEL_OFFSET_PX)
        cv2.putText(image, label, middle, cv2.FONT_HERSHEY_SIMPLEX, settings.label_font_scale, color, 1, cv2.LINE_AA)
    for index, player in enumerate(players):
        path = (
            [court_to_canvas(point, settings) for point in player_trails_ft[index]]
            if index < len(player_trails_ft)
            else []
        )
        _draw_fading_trail(image, path, player_color(player, settings), settings)
    trail = [court_to_canvas(point, settings) for point in ball_trail_ft]
    for older, newer in itertools.pairwise(trail):
        cv2.line(image, older, newer, settings.ball_color, 1)
    for player in hidden:
        center = court_to_canvas(player.position_ft, settings)
        cv2.circle(image, center, settings.player_radius_px, settings.line_color, HIDDEN_RING_PX + 2, cv2.LINE_AA)
        cv2.circle(
            image, center, settings.player_radius_px, player_color(player, settings), HIDDEN_RING_PX, cv2.LINE_AA
        )
    for index, player in enumerate(players):
        center = court_to_canvas(player.position_ft, settings)
        color = player_color(player, settings)
        cv2.circle(image, center, settings.player_radius_px, color, cv2.FILLED, cv2.LINE_AA)
        cv2.circle(image, center, settings.player_radius_px, settings.line_color, 2, cv2.LINE_AA)
        number = numbers[index] if index < len(numbers) else None
        if number is not None:
            _draw_number(image, center, number, color, settings)
    if trail:
        ball_center = _ball_center(trail[-1], [court_to_canvas(p.position_ft, settings) for p in players], settings)
        cv2.circle(image, ball_center, settings.ball_radius_px + 2, settings.line_color, cv2.FILLED, cv2.LINE_AA)
        cv2.circle(image, ball_center, settings.ball_radius_px, settings.ball_color, cv2.FILLED, cv2.LINE_AA)
    return image


def _ball_center(
    ball: tuple[int, int], player_centers: Sequence[tuple[int, int]], settings: RenderSettings
) -> tuple[int, int]:
    """Place the ball where it can be seen: on the rim of a dot that would hide it.

    Args:
        ball: Ball center, canvas pixels.
        player_centers: Dot centers, canvas pixels.
        settings: Dot and ball sizes.

    Returns:
        The ball center, moved up and right by a dot radius when it lies inside a player's dot (so a held
        ball sits on its holder without covering the number); unchanged otherwise.
    """
    reach_px = settings.player_radius_px
    if any(math.hypot(ball[0] - x, ball[1] - y) <= reach_px for x, y in player_centers):
        return (ball[0] + reach_px, ball[1] - reach_px)
    return ball


def _draw_number(
    image: ImageArray, center: tuple[int, int], number: int, dot_color: Color, settings: RenderSettings
) -> None:
    """Write a jersey number centered in a dot, in black or white, whichever reads on the dot's color."""
    text = str(number)
    (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, settings.number_font_scale, 1)
    color = (0, 0, 0) if sum(dot_color) / len(dot_color) > BRIGHT_COLOR_LEVEL else (255, 255, 255)
    origin = (center[0] - width // 2, center[1] + height // 2)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, settings.number_font_scale, color, 1, cv2.LINE_AA)


def draw_overlay(
    frame: ImageArray,
    players: Sequence[CourtPlayer],
    player_boxes: Sequence[Box],
    ball_boxes: Sequence[Box],
    settings: RenderSettings,
    numbers: Sequence[int | None] = (),
) -> ImageArray:
    """Draw detection boxes on a broadcast frame in the map's colors.

    Args:
        frame: BGR frame, shape (H, W, 3), uint8. Not modified.
        players: Players on court; their team picks the box color.
        player_boxes: Each player's box, pixels, same order as players.
        ball_boxes: Ball boxes to draw, pixels (zero or one in practice).
        settings: Colors and box thickness.
        numbers: Jersey number per player, same order as players; a tag above the box when known.

    Returns:
        A copy of the frame with the boxes drawn.
    """
    overlay = frame.copy()
    colored = [(box, player_color(player, settings)) for player, box in zip(players, player_boxes, strict=True)]
    for (x1, y1, x2, y2), color in [*colored, *[(box, settings.ball_color) for box in ball_boxes]]:
        cv2.rectangle(overlay, (round(x1), round(y1)), (round(x2), round(y2)), color, settings.box_thickness_px)
    for index, ((x1, y1, _, _), color) in enumerate(colored):
        number = numbers[index] if index < len(numbers) else None
        if number is not None:
            _draw_tag(overlay, (round(x1), round(y1)), f"#{number}", color)
    return overlay


def _draw_tag(image: ImageArray, corner: tuple[int, int], text: str, color: Color) -> None:
    """Write a label on a filled tag in a color, sitting on the top-left corner of a box."""
    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, TAG_FONT_SCALE, 2)
    top_left = (corner[0], corner[1] - height - baseline - 2)
    cv2.rectangle(image, top_left, (corner[0] + width + 6, corner[1]), color, cv2.FILLED)
    cv2.putText(
        image,
        text,
        (corner[0] + 3, corner[1] - baseline),
        cv2.FONT_HERSHEY_SIMPLEX,
        TAG_FONT_SCALE,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def fit_width(image: ImageArray, width_px: int) -> ImageArray:
    """Resize an image to a width, keeping its aspect ratio, with an even height (H.264 needs even sizes).

    Args:
        image: BGR image, shape (H, W, 3), uint8.
        width_px: Target width, pixels.

    Returns:
        The resized image, shape (even height, width_px, 3).
    """
    height_px = round(image.shape[0] * width_px / image.shape[1]) // 2 * 2
    return np.asarray(cv2.resize(image, (width_px, height_px), interpolation=cv2.INTER_AREA), dtype=np.uint8)


def stack_frames(top: ImageArray, bottom: ImageArray, width_px: int) -> ImageArray:
    """Put one image above another at a common width.

    Args:
        top: BGR image shown on top, uint8.
        bottom: BGR image shown below, uint8.
        width_px: Output width, pixels.

    Returns:
        The stacked image, width width_px.
    """
    return np.vstack([fit_width(top, width_px), fit_width(bottom, width_px)])

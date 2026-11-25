"""NBA court dimensions and landmark coordinates, in feet.

Court frame: origin at the corner where the left baseline meets the near
sideline. x runs along the length (0 to 94 ft), y runs across the width
(0 to 50 ft). The left basket sits at x = BASKET_OFFSET_FT, y = 25.
"""

from __future__ import annotations

COURT_LENGTH_FT: float = 94.0
COURT_WIDTH_FT: float = 50.0
BASKET_OFFSET_FT: float = 5.25  # baseline to rim center
LANE_LENGTH_FT: float = 19.0  # baseline to free-throw line
LANE_WIDTH_FT: float = 16.0
THREE_POINT_CORNER_Y_FT: float = 3.0  # corner three runs 3 ft inside each sideline
THREE_POINT_CORNER_LENGTH_FT: float = 14.0  # baseline to where the corner line meets the arc
THREE_POINT_RADIUS_FT: float = 23.75

_MID_Y: float = COURT_WIDTH_FT / 2
_LANE_NEAR_Y: float = _MID_Y - LANE_WIDTH_FT / 2
_LANE_FAR_Y: float = _MID_Y + LANE_WIDTH_FT / 2


def _left_half_landmarks() -> dict[str, tuple[float, float]]:
    """Return the named landmarks of the left half court.

    Returns:
        Mapping of landmark name to (x_ft, y_ft) in the court frame.
    """
    return {
        "baseline_near_corner": (0.0, 0.0),
        "baseline_far_corner": (0.0, COURT_WIDTH_FT),
        "lane_baseline_near": (0.0, _LANE_NEAR_Y),
        "lane_baseline_far": (0.0, _LANE_FAR_Y),
        "free_throw_near": (LANE_LENGTH_FT, _LANE_NEAR_Y),
        "free_throw_far": (LANE_LENGTH_FT, _LANE_FAR_Y),
        "three_corner_baseline_near": (0.0, THREE_POINT_CORNER_Y_FT),
        "three_corner_baseline_far": (0.0, COURT_WIDTH_FT - THREE_POINT_CORNER_Y_FT),
        "three_corner_break_near": (THREE_POINT_CORNER_LENGTH_FT, THREE_POINT_CORNER_Y_FT),
        "three_corner_break_far": (
            THREE_POINT_CORNER_LENGTH_FT,
            COURT_WIDTH_FT - THREE_POINT_CORNER_Y_FT,
        ),
        "three_top_of_arc": (BASKET_OFFSET_FT + THREE_POINT_RADIUS_FT, _MID_Y),
        "half_court_near": (COURT_LENGTH_FT / 2, 0.0),
        "half_court_far": (COURT_LENGTH_FT / 2, COURT_WIDTH_FT),
        "center_circle_center": (COURT_LENGTH_FT / 2, _MID_Y),
    }


def mirror_to_right(point: tuple[float, float]) -> tuple[float, float]:
    """Mirror a left-half point onto the right half of the court.

    Args:
        point: (x_ft, y_ft) in the court frame.

    Returns:
        The point reflected across the half-court line, (94 - x, y).
    """
    return (COURT_LENGTH_FT - point[0], point[1])


def build_landmarks() -> dict[str, tuple[float, float]]:
    """Return every named landmark for both halves of the court.

    Left-half names are prefixed ``left_``, right-half names ``right_``.
    Points on the half-court line appear under both prefixes with equal coordinates.

    Returns:
        Mapping of landmark name to (x_ft, y_ft).
    """
    left = _left_half_landmarks()
    landmarks = {f"left_{name}": point for name, point in left.items()}
    landmarks.update({f"right_{name}": mirror_to_right(point) for name, point in left.items()})
    return landmarks


LANDMARKS_FT: dict[str, tuple[float, float]] = build_landmarks()

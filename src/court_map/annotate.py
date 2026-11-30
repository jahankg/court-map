"""Click court landmarks on one frame and save them, to seed the homography.

The landmark file is JSON:

    {"frame_index": 0,
     "points": [{"name": "left_free_throw_near", "pixel": [412.0, 388.5]}, ...]}

Names come from ``court_map.court.LANDMARKS_FT``. The click tool walks through
one half's landmarks: click each one you can see, press ``s`` to skip a hidden
one, ``u`` to undo, ``q`` to finish. At least 4 points are needed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from court_map.court import LANDMARKS_FT
from court_map.geometry import MIN_HOMOGRAPHY_POINTS, FloatArray
from court_map.io import ImageArray

Half = Literal["left", "right"]
PixelPoint = tuple[float, float]

KEY_SKIP: str = "s"
KEY_UNDO: str = "u"
KEY_QUIT: str = "q"
WINDOW_NAME: str = "court-map: click landmarks"
MARKER_RADIUS_PX: int = 6
MARKER_COLOR: tuple[int, int, int] = (0, 255, 255)
PROMPT_COLOR: tuple[int, int, int] = (0, 0, 255)
PROMPT_POSITION_PX: tuple[int, int] = (20, 40)
PROMPT_SCALE: float = 0.9
WAIT_KEY_MS: int = 30


@dataclass(frozen=True)
class LandmarkSet:
    """Clicked landmarks on one frame.

    Attributes:
        frame_index: 0-based frame the clicks were made on.
        names: Landmark names, in click order.
        pixels: Clicked positions, one (x_px, y_px) per name.
    """

    frame_index: int
    names: tuple[str, ...]
    pixels: tuple[PixelPoint, ...]

    def pixel_array(self) -> FloatArray:
        """Return the clicked pixels as an (N, 2) array.

        Returns:
            Pixels, float64.
        """
        return np.array(self.pixels, dtype=np.float64).reshape(-1, 2)

    def court_array(self) -> FloatArray:
        """Return each landmark's court position as an (N, 2) array.

        Returns:
            Court points, feet, float64.
        """
        return np.array([LANDMARKS_FT[name] for name in self.names], dtype=np.float64).reshape(-1, 2)


@dataclass(frozen=True)
class LandmarksFileNotFound:
    """No landmark file exists at the path.

    Attributes:
        path: The path given.
    """

    path: Path


@dataclass(frozen=True)
class InvalidLandmarksFile:
    """The file is not valid landmark JSON.

    Attributes:
        reason: What is wrong, for the user.
    """

    reason: str


@dataclass(frozen=True)
class UnknownLandmark:
    """A point names a landmark that does not exist.

    Attributes:
        name: The unknown name.
    """

    name: str


type LandmarkLoadResult = LandmarkSet | LandmarksFileNotFound | InvalidLandmarksFile | UnknownLandmark


def landmarks_to_json(landmarks: LandmarkSet) -> str:
    """Serialize landmarks to the landmark-file JSON format.

    Args:
        landmarks: The landmarks.

    Returns:
        Indented JSON text.
    """
    points = [{"name": n, "pixel": list(p)} for n, p in zip(landmarks.names, landmarks.pixels, strict=True)]
    return json.dumps({"frame_index": landmarks.frame_index, "points": points}, indent=2)


def parse_landmarks(text: str) -> LandmarkSet | InvalidLandmarksFile | UnknownLandmark:
    """Parse landmark-file JSON.

    Args:
        text: File contents.

    Returns:
        LandmarkSet on success.
        InvalidLandmarksFile if the JSON or its structure is wrong.
        UnknownLandmark if a name is not in ``LANDMARKS_FT``.
    """
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        return InvalidLandmarksFile(f"not valid JSON: {error.msg} at line {error.lineno}")
    if not isinstance(data, dict) or not isinstance(data.get("frame_index"), int) or data["frame_index"] < 0:
        return InvalidLandmarksFile('expected an object with a non-negative integer "frame_index"')
    points = data.get("points")
    if not isinstance(points, list):
        return InvalidLandmarksFile('expected a "points" list')
    names: list[str] = []
    pixels: list[PixelPoint] = []
    for point in points:
        pixel = point.get("pixel") if isinstance(point, dict) else None
        name = point.get("name") if isinstance(point, dict) else None
        if not isinstance(name, str) or not isinstance(pixel, list) or len(pixel) != 2:
            return InvalidLandmarksFile('each point needs a "name" string and a "pixel" [x, y] pair')
        if not all(isinstance(v, int | float) for v in pixel):
            return InvalidLandmarksFile(f'pixel for "{name}" must be two numbers')
        if name not in LANDMARKS_FT:
            return UnknownLandmark(name)
        names.append(name)
        pixels.append((float(pixel[0]), float(pixel[1])))
    return LandmarkSet(data["frame_index"], tuple(names), tuple(pixels))


def load_landmarks(path: Path) -> LandmarkLoadResult:
    """Read and parse a landmark file.

    Args:
        path: The JSON file.

    Returns:
        As ``parse_landmarks``, or LandmarksFileNotFound if the file is missing.
    """
    if not path.is_file():
        return LandmarksFileNotFound(path)
    return parse_landmarks(path.read_text())


@dataclass(frozen=True)
class ClickSession:
    """Progress through the landmark prompts.

    Attributes:
        frame_index: Frame being annotated.
        prompts: Landmark names to ask for, in order.
        position: Index of the current prompt; equal to len(prompts) when done.
        names: Names clicked so far.
        pixels: Clicked positions so far.
        history: Prompt positions before each click or skip, for undo.
    """

    frame_index: int
    prompts: tuple[str, ...]
    position: int = 0
    names: tuple[str, ...] = ()
    pixels: tuple[PixelPoint, ...] = ()
    history: tuple[int, ...] = ()

    def is_done(self) -> bool:
        """Return True when every prompt has been clicked or skipped.

        Returns:
            Whether the session has no prompts left.
        """
        return self.position >= len(self.prompts)

    def current_prompt(self) -> str:
        """Return the text to show for the current prompt.

        Returns:
            The landmark name to click, or a finished message.
        """
        if self.is_done():
            return f"done ({len(self.names)} points) - press {KEY_QUIT}"
        return f"click {self.prompts[self.position]}  [{KEY_SKIP}]kip [{KEY_UNDO}]ndo [{KEY_QUIT}]uit"


def half_prompts(half: Half) -> tuple[str, ...]:
    """Return the landmark names to ask for on one half, nearest the basket first.

    Args:
        half: Which half of the court is in view.

    Returns:
        Names from ``LANDMARKS_FT`` with that half's prefix.
    """
    return tuple(name for name in LANDMARKS_FT if name.startswith(f"{half}_"))


def apply_click(session: ClickSession, pixel: PixelPoint) -> ClickSession:
    """Record a click for the current prompt and move to the next one.

    Args:
        session: Current progress.
        pixel: Clicked (x_px, y_px).

    Returns:
        The updated session; unchanged if every prompt is done.
    """
    if session.is_done():
        return session
    return replace(
        session,
        position=session.position + 1,
        names=(*session.names, session.prompts[session.position]),
        pixels=(*session.pixels, pixel),
        history=(*session.history, session.position),
    )


def apply_skip(session: ClickSession) -> ClickSession:
    """Skip the current prompt (the landmark is hidden or off screen).

    Args:
        session: Current progress.

    Returns:
        The updated session; unchanged if every prompt is done.
    """
    if session.is_done():
        return session
    return replace(session, position=session.position + 1, history=(*session.history, session.position))


def apply_undo(session: ClickSession) -> ClickSession:
    """Undo the last click or skip.

    Args:
        session: Current progress.

    Returns:
        The session before the last action; unchanged if there is nothing to undo.
    """
    if not session.history:
        return session
    previous = session.history[-1]
    was_click = bool(session.names) and session.names[-1] == session.prompts[previous]
    return replace(
        session,
        position=previous,
        names=session.names[:-1] if was_click else session.names,
        pixels=session.pixels[:-1] if was_click else session.pixels,
        history=session.history[:-1],
    )


@dataclass(frozen=True)
class AnnotationSaved:
    """The landmarks were written.

    Attributes:
        path: The landmark file.
        point_count: Points saved.
    """

    path: Path
    point_count: int


@dataclass(frozen=True)
class NotEnoughPoints:
    """The user finished with too few points; nothing was saved.

    Attributes:
        count: Points clicked.
        required: Points needed.
    """

    count: int
    required: int


@dataclass(frozen=True)
class FrameNotInVideo:
    """The requested frame could not be read.

    Attributes:
        frame_index: The frame asked for.
    """

    frame_index: int


type AnnotationResult = AnnotationSaved | NotEnoughPoints | FrameNotInVideo


def _draw_session(frame: ImageArray, session: ClickSession) -> ImageArray:
    """Draw the clicked points and the current prompt on a copy of the frame.

    Args:
        frame: The frame being annotated.
        session: Current progress.

    Returns:
        A new image to display.
    """
    image = frame.copy()
    for x, y in session.pixels:
        cv2.circle(image, (round(x), round(y)), MARKER_RADIUS_PX, MARKER_COLOR, 2)
    cv2.putText(
        image, session.current_prompt(), PROMPT_POSITION_PX, cv2.FONT_HERSHEY_SIMPLEX, PROMPT_SCALE, PROMPT_COLOR, 2
    )
    return image


def run_click_tool(video_path: Path, frame_index: int, half: Half, output_path: Path) -> AnnotationResult:
    """Open a window on one frame, collect landmark clicks and save them.

    Interactive: needs a display. Not covered by automated tests; the session
    logic it drives (``apply_click``, ``apply_skip``, ``apply_undo``) is.

    Args:
        video_path: The clip.
        frame_index: 0-based frame to annotate; tracking starts here.
        half: Which half of the court is in view.
        output_path: Where to write the landmark JSON.

    Returns:
        AnnotationSaved with the point count.
        NotEnoughPoints if fewer than 4 were clicked (nothing is saved).
        FrameNotInVideo if the frame cannot be read.
    """
    capture = cv2.VideoCapture(str(video_path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, raw_frame = capture.read()
    capture.release()
    if not ok:
        return FrameNotInVideo(frame_index)
    frame = np.asarray(raw_frame, dtype=np.uint8)
    clicks: list[PixelPoint] = []
    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(
        WINDOW_NAME,
        lambda event, x, y, _flags, _param: (
            clicks.append((float(x), float(y))) if event == cv2.EVENT_LBUTTONDOWN else None
        ),
    )
    session = ClickSession(frame_index, half_prompts(half))
    while True:
        while clicks:
            session = apply_click(session, clicks.pop(0))
        cv2.imshow(WINDOW_NAME, _draw_session(frame, session))
        key = cv2.waitKey(WAIT_KEY_MS) & 0xFF
        if key == ord(KEY_QUIT):
            break
        if key == ord(KEY_SKIP):
            session = apply_skip(session)
        elif key == ord(KEY_UNDO):
            session = apply_undo(session)
    cv2.destroyWindow(WINDOW_NAME)
    if len(session.names) < MIN_HOMOGRAPHY_POINTS:
        return NotEnoughPoints(len(session.names), MIN_HOMOGRAPHY_POINTS)
    output_path.write_text(landmarks_to_json(LandmarkSet(frame_index, session.names, session.pixels)))
    return AnnotationSaved(output_path, len(session.names))

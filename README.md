# court-map

Rebuild a basketball possession as a top-down court map from ordinary broadcast video. No sensors, no tracking data, just the pixels.

<p align="center">
  <img src="docs/demo.gif" alt="Broadcast clip with player boxes above, and the live court map below">
</p>

The idea comes from a football version I saw that overlays boxes on the clip and plots the players on a field below it. This does the same for a half-court basketball possession: boxes and jersey numbers on the clip, and a live 94 x 50 ft court map under it with team colors, route trails, the ball, passes and shots.

Input: a short broadcast clip of one half-court possession.

Output:

- `court_map.mp4`: a top-down NBA court (94 x 50 ft) with players colored by team, the ball and its trail, and an arrow for each pass.
- `demo.mp4`: the original clip with a box and jersey number around each detected player (in team colors) and the ball, with the court map below it.
- `events.csv`: each pass and shot with its team, start and end frame, and where the ball left and arrived, in court feet.
- `positions.csv`: every player and the ball, per frame, in court feet. Ball rows are labelled `ball` (detected, no holder), `ball_held` (drawn on its holder) or `ball_in_flight` (interpolated along a pass or shot). Players the detector missed but the rest of the clip places are labelled `player_inferred`.

## Install

Needs macOS on Apple Silicon (the detector runs on the GPU through PyTorch MPS, and the MP4 is written as H.264 by macOS AVFoundation) and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12 .venv
```

```bash
uv pip install --python .venv -e ".[dev]"
```

All dependencies are pinned in `pyproject.toml`. The YOLO weights (`yolo11m.pt`, 39 MB) download automatically on first run into the current folder; pass `--weights models/yolo11m.pt` to keep them in `models/` (ignored by git).

**If `import court_map` fails after installing:** some macOS setups mark the editable-install file hidden, and Python 3.12.16+ skips hidden `.pth` files. Clear the flag:

```bash
chflags nohidden .venv/lib/python3.12/site-packages/__editable__.court_map-0.1.0.pth
```

## Run

1. **Click landmarks once.** Opens the first frame; click each landmark you can see, `s` to skip a hidden one, `u` to undo, `q` to finish. At least 4 points, spread across the floor (the four paint corners plus the free-throw line ends work well). Use `--half right` if the right basket is in view, and `--frame N` if frame 0 is a poor view of the court.

```bash
.venv/bin/python -m court_map annotate data/clip.mp4 --half left --out data/landmarks.json
```

2. **Process the clip.**

```bash
.venv/bin/python -m court_map run data/clip.mp4 --landmarks data/landmarks.json --out-dir out --weights models/yolo11m.pt
```

The COCO "sports ball" class rarely finds a basketball at broadcast distance. Pass `--weights models/BODD_yolov8n_0001.onnx` instead: the [E-BARD](https://huggingface.co/GabrieleGiudici/E-BARD-detection-models) YOLOv8n basketball model (CC-BY-4.0, trained on NBA broadcast frames). Use the `.onnx` file: it holds only weights and runs through OpenCV. The repo's `.pt` file is flagged unsafe by Hugging Face's scanner. Verify the download against the repo's `SHA256SUMS.txt`. It also detects referees (kept off the map) and the hoop (used to tell shots from passes). With this model the ball is also searched in a 3 x 2 grid of overlapping tiles: the model's fixed 704 px input shrinks a 1080p frame to about a third, and each tile far less, so the ball is twice as big. This runs the model seven times per frame (about 0.7 s per frame on a laptop CPU).

Add `--jersey-numbers` to read jersey numbers with [EasyOCR](https://github.com/JaidedAI/EasyOCR) (pinned in `pyproject.toml`) and re-join a player's track after they are hidden. On first use EasyOCR downloads about 100 MB of models into `~/.EasyOCR`. It reads every third frame and adds about a minute per 10 s of 1080p clip on a CPU. The numbers it reads are also written in the map dots and on the clip boxes, but only where a track's reads agree (at least 5 reads, clearly ahead of any other number, and never the same number twice on one team at once). `--team-names DARKER LIGHTER` adds a legend to the map.

For broadcast footage, add `--ignore-region X1 Y1 X2 Y2` (pixels, repeatable) for each fixed on-screen graphic such as the score bar. Graphics do not move with the camera and otherwise drag the camera-motion estimate toward "no movement".

It prints the output paths and six counts: frames processed, frames where the camera homography was held, frames where the ball was detected, frames where the map draws it (detected or inferred), passes and shots. On failure it prints what went wrong, for example `failed: TooFewPoints(count=3, required=4)`, and exits with code 1.

### CSV columns

| Column | Meaning |
|---|---|
| `frame` | 0-based frame number |
| `label` | `player` (any person on court) or `ball` |
| `x_ft` | Along the court length, 0 at the left baseline, 94 at the right |
| `y_ft` | Across the court, 0 at the near sideline, 50 at the far one |
| `team` | `0` or `1`; empty for the ball and for people with no team (referees) |
| `is_owner` | `1` for the player who has the ball |

## Test

```bash
.venv/bin/pytest
```

```bash
.venv/bin/mypy
```

```bash
.venv/bin/ruff check src tests && .venv/bin/ruff format --check src tests
```

The tests need no footage and no model weights: the detector is replaced by a fake, and the end-to-end test builds a synthetic clip with two red and two blue players and one scripted pass, then checks the run finds exactly that pass.

## How it works

| Module | Job | Pure? |
|---|---|---|
| `court.py` | NBA dimensions and 28 named landmarks, in feet | yes |
| `geometry.py` | Fit the pixel-to-court homography; project points | yes |
| `teams.py` | Jersey color (floor pixels masked out), k-means team centroids, team assignment | yes |
| `passes.py` | Ball owner per frame; holds; passes between teammates and shots | yes |
| `player_tracks.py` | Link players across frames; majority-vote teams per track | yes |
| `hidden.py` | Place players the detector missed, from the whole clip | yes |
| `jerseys.py` | Read jersey numbers (OCR at the edge); re-join tracks by number | OCR |
| `ball_path.py` | Drop impossible ball detections; place the ball on its holder or along a pass or shot | yes |
| `tracking.py` | Follow camera motion (ORB + RANSAC) and hold the last good homography | yes (OpenCV, no I/O) |
| `detect.py` | YOLO at two resolutions, merged with IoU non-maximum suppression | model |
| `render.py` | Draw the court, players, ball trail and pass arrows | yes |
| `annotate.py` | Landmark file format and the click tool | file + window |
| `io.py` | Read the clip; write the MP4 and CSV | file |
| `pipeline.py` | Wire the stages together | calls all |

Functions that can fail on real data return a descriptive result type (for example `HomographyFit | TooFewPoints | CollinearPoints | ...`) instead of raising, and callers handle each case.

## How it works

1. **Detection.** A pretrained YOLO11 model (COCO weights, no training) finds people and the ball. Each frame runs at 640 and 1280 px and the results are merged with IoU-based non-maximum suppression, so players bunched in the paint and the small ball are not missed.
2. **Court mapping.** Four or more court landmarks (paint corners, free-throw line ends) are clicked once on the first frame and fit to their real positions in feet with a homography: a 3x3 matrix that maps any floor pixel to court feet.
3. **Camera motion.** Broadcast cameras pan and zoom. Each frame is matched to the last good frame with ORB features on the floor and stands (players masked out), and a RANSAC homography gives the camera motion. If matching fails or the court would jump implausibly far, the last good homography is held.
4. **Positions.** Each player's feet (bottom-center of the box) are projected to the court; people projected off the court (fans, bench) are dropped.
5. **Teams.** k-means (k = 2) on jersey color in Lab space, with floor-colored pixels masked out. Centroids are locked on the first frame and every later player is matched to the nearest by L2 distance, so teams never swap mid-clip. People far from both colors (referees) get no team.
6. **Tracks.** Players are linked frame to frame by nearest neighbour in court feet, and each track's team is its majority vote. With `--jersey-numbers`, track pieces with the same number and team that never overlap in time are joined. A piece with no readable number that starts or ends within 1.5 s of a numbered piece of the same team, at a running pace from it and never in the same frame, is taken to be the same player and gets that number too (unless two numbered players fit about equally). Tracks seen for under 5 frames, or outside the court lines for most of their frames (sideline staff, fans), are left off the map. After the ball is placed, a frame never shows more than 5 players per team: the extras (track fragments, duplicate boxes, people at the court edge) are the shortest-lived tracks and are hidden, but the ball holder always stays. On the test clip 95 of 329 frames had 6 or more players on a team before this. Positions are then smoothed with a centered moving average (±3 frames) so the dots stop jittering.
7. **Ball, passes and shots.** A detected ball that would have to move faster than 75 ft/s from the last trusted one is dropped as a false detection. The nearest player within 4 ft of the ball has it; 3 such frames make a hold. If the ball is seen at the hoop after a hold, that hold ended in a shot. Otherwise a hand-off to a teammate is a pass. The map draws the ball on its holder between detections and flies it along each pass, or to the rim and on to the rebounder.
8. **Hidden players.** Once the whole clip is processed, the missing players are placed from what happens around them. A player who vanishes beside someone and a same-team player who appears beside someone within 3 s at a reachable distance (0.25 ft/frame) are one person: the gap is walked between them. A player who first appears beside another is placed behind that player, moving with them, for the up to 4 s before; one who vanishes beside another is placed behind them after. Only tracks seen for at least 1 s are placed, longest first, and nothing is placed when a team already has 5 on court. These dots are drawn on the map and written as `player_inferred`, but have no box on the clip. On the test clip this adds a player on 80 of 329 frames, and 50 more frames show a full team.

### Modules

| Module | Job | Pure? |
|---|---|---|
| `court.py` | NBA dimensions and 28 named landmarks, in feet | yes |
| `geometry.py` | Fit the pixel-to-court homography; project points | yes |
| `teams.py` | Jersey color (floor pixels masked out), k-means team centroids, team assignment | yes |
| `passes.py` | Ball owner per frame; holds; passes between teammates and shots | yes |
| `player_tracks.py` | Link players across frames; majority-vote teams per track | yes |
| `hidden.py` | Place players the detector missed, from the whole clip | yes |
| `jerseys.py` | Read jersey numbers (OCR at the edge); re-join tracks by number | OCR |
| `ball_path.py` | Drop impossible ball detections; place the ball on its holder or along a pass or shot | yes |
| `tracking.py` | Follow camera motion (ORB + RANSAC) and hold the last good homography | yes (OpenCV, no I/O) |
| `detect.py` | YOLO at two resolutions, merged with IoU non-maximum suppression | model |
| `render.py` | Draw the court, players, ball trail and pass arrows | yes |
| `annotate.py` | Landmark file format and the click tool | file + window |
| `io.py` | Read the clip; write the MP4 and CSV | file |
| `pipeline.py` | Wire the stages together | calls all |

Functions that can fail on real data return a descriptive result type (for example `HomographyFit | TooFewPoints | CollinearPoints | ...`) instead of raising, and callers handle each case.

## Accuracy and limits

On a 329-frame 1080p broadcast test clip the ball was detected on court in 75 frames and drawn on 288. Against hand labels at 18 keyframes (6 held, 12 in flight) the map was right at 17; the one miss is a frame where the ball has just left the shooter's hand. That is a small hand-labelled check, not a benchmark.

- One manual step: landmarks are clicked once per clip.
- Player tracks break when players overlap; jersey numbers are read on about 1 crop in 4, so they re-join only some tracks (42 pieces became 41 on the test clip).
- A player hidden behind another gets a narrow box that holds mostly the other player, and the tracker can hand their id to that player when the two stand a foot apart. Their team can then be wrong. Penalising team changes when linking tracks, and measuring color only outside nested boxes, were tried; neither helped on the test clip, and the first broke the pass detection.
- The ball is small and blurred in broadcast video. With the E-BARD model and ball tiles it is detected in about a quarter of frames; the map shows it on most others by following its holder. A throw at the rim needs the thrower to start at least 4 ft from the basket to count as a shot, which drops dead-ball tosses; the pipeline does not read the game clock.
- Camera tracking chains frame to frame and slowly drifts over long clips (tested for clips up to about 15 s).
- Team colors are fit on the first frame; two dark jerseys, or a jersey close to the floor color, split poorly.
- Thresholds (pass distance, player and ball speed, flight time, hold length) assume 30 fps.

## Footage

Only use clips you have the rights to. No video is included in this repository, and the test clip I used is not published. Share the generated court map, not the broadcast footage.

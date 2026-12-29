from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

# Shared pose definitions live with the tracking code. Add that directory so
# this renderer also works when launched directly from the command line.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tracking"))
from app import CONNECTIONS


UPPER = {"head", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
         "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index",
         "right_index", "left_thumb", "right_thumb"}
LOWER = {"waist", "left_hip", "right_hip", "left_knee", "right_knee",
         "left_ankle", "right_ankle", "left_heel", "right_heel", "left_toe", "right_toe"}
TORSO = {"waist", "left_shoulder", "right_shoulder", "left_hip", "right_hip"}


def visible_pose(row, mode: str):
    """Use the full tracked pose as the source, then hide irrelevant joints.

    The old renderer blended the visible half with a neutral pose before
    masking the other half. That made the isolated views look like a second,
    poorly reconstructed dancer. These views now reuse the same full-body
    track and only filter what is drawn.
    """
    points = {name: (value["x"], value["y"])
             for name, value in row["points"].items()}
    confidence = {name: float(value.get("confidence", 0.0))
                  for name, value in row["points"].items()}
    if mode == "lower":
        allowed = LOWER | TORSO
    elif mode == "upper":
        allowed = UPPER | TORSO
    else:
        return points, confidence
    return ({name: value for name, value in points.items() if name in allowed},
            {name: value for name, value in confidence.items() if name in allowed})


def waist_cut_y(row, height: int, mode: str) -> int:
    """Return a per-frame waist split with a small overlap for context."""
    points = row.get("points", {})
    waist = points.get("waist")
    if waist is None:
        hips = [points[name] for name in ("left_hip", "right_hip") if name in points]
        waist_y = sum(p["y"] for p in hips) / len(hips) if hips else 0.5
    else:
        waist_y = waist["y"]
    # Lower view gets a little torso; upper view gets a little groin/upper leg.
    overlap = 0.105
    split = waist_y + overlap if mode == "upper" else waist_y - overlap
    return max(0, min(height, int(split * height)))


def blend_pose(row, neutral, moving: str):
    points, confidence = {}, {}
    for name, value in row["points"].items():
        use_current = (moving == "lower" and name in LOWER) or (moving == "upper" and name in UPPER) or moving == "full"
        src = value if use_current else neutral["points"].get(name, value)
        points[name] = (src["x"], src["y"])
        confidence[name] = float(src.get("confidence", 0.0))
    return points, confidence


def _center(points, names):
    """Return the mean position of available anchor points."""
    values = [points[name] for name in names if name in points]
    if not values:
        return None
    return (sum(p["x"] for p in values) / len(values),
            sum(p["y"] for p in values) / len(values))


def blend_in_place(row, neutral, moving: str):
    """Move only the selected body half, preserving its shape but removing travel.

    The lower body is rooted at the hip/waist center and the upper body at the
    shoulder center.  Each moving half is translated so that its root stays at
    the neutral frame's root.  This keeps steps and arm gestures while removing
    the apparent sideways lean created by combining a travelling half with a
    frozen half.
    """
    points, confidence = blend_pose(row, neutral, moving)
    if moving == "lower":
        anchor_names = ("waist", "left_hip", "right_hip")
        moving_names = LOWER
    elif moving == "upper":
        anchor_names = ("left_shoulder", "right_shoulder")
        moving_names = UPPER
    else:
        return points, confidence

    current_anchor = _center(row["points"], anchor_names)
    neutral_anchor = _center(neutral["points"], anchor_names)
    if current_anchor is None or neutral_anchor is None:
        return points, confidence

    dx = neutral_anchor[0] - current_anchor[0]
    dy = neutral_anchor[1] - current_anchor[1]
    for name in moving_names:
        if name in points:
            points[name] = (points[name][0] + dx, points[name][1] + dy)
    return points, confidence


def draw_skeleton(canvas, points, confidence, connections, color_scale=1.0):
    h, w = canvas.shape[:2]
    for a, b in connections:
        if a not in points or b not in points:
            continue
        p1 = (int(points[a][0] * w), int(points[a][1] * h))
        p2 = (int(points[b][0] * w), int(points[b][1] * h))
        strength = min(confidence.get(a, 0.0), confidence.get(b, 0.0)) * color_scale
        if strength < 0.18:
            continue
        cv2.line(canvas, p1, p2, (int(50 * strength), int(220 * strength), int(100 * strength)), 6, cv2.LINE_AA)
    # A central virtual spine chain makes torso articulation visible instead of
    # representing the torso only as two shoulder-to-waist diagonals. These are
    # inferred control points, not directly observed vertebrae.
    hips = [points[name] for name in ("left_hip", "right_hip") if name in points]
    shoulders = [points[name] for name in ("left_shoulder", "right_shoulder") if name in points]
    head = points.get("head")
    if hips and shoulders:
        pelvis = (sum(p[0] for p in hips) / len(hips), sum(p[1] for p in hips) / len(hips))
        ribcage = (sum(p[0] for p in shoulders) / len(shoulders), sum(p[1] for p in shoulders) / len(shoulders))
        lumbar = ((pelvis[0] + ribcage[0]) / 2, (pelvis[1] + ribcage[1]) / 2)
        neck = head or ribcage
        spine = [pelvis, lumbar, ribcage, neck]
        for a, b in zip(spine, spine[1:]):
            cv2.line(canvas, (int(a[0] * w), int(a[1] * h)), (int(b[0] * w), int(b[1] * h)),
                     (30, 170, 255), 5, cv2.LINE_AA)
        for p in spine[1:-1]:
            cv2.circle(canvas, (int(p[0] * w), int(p[1] * h)), 9, (30, 170, 255), -1, cv2.LINE_AA)
    for name, xy in points.items():
        p = (int(xy[0] * w), int(xy[1] * h))
        strength = confidence.get(name, 0.0) * color_scale
        if strength < 0.18:
            continue
        cv2.circle(canvas, p, 8, (int(255 * strength), int(190 * strength), int(50 * strength)), -1, cv2.LINE_AA)
        cv2.circle(canvas, p, 11, (255, 255, 255), 1, cv2.LINE_AA)


def panel(row, neutral, source, mode, title):
    h, w = source.shape[:2]
    if mode in ("lower", "upper"):
        points, confidence = visible_pose(row, mode)
    else:
        # The full and original-overlay views must use the current tracked pose.
        # Passing "original" into blend_pose would otherwise select the neutral
        # pose because only "full" is treated as current there.
        points, confidence = blend_pose(row, neutral, "full")
    canvas = np.zeros_like(source)
    if mode == "lower":
        cut_y = waist_cut_y(row, h, mode)
        canvas[cut_y:] = source[cut_y:]
    elif mode == "upper":
        cut_y = waist_cut_y(row, h, mode)
        canvas[:cut_y] = source[:cut_y]
    elif mode == "full":
        canvas[:] = 0
    else:  # original overlay
        canvas[:] = source
    cut_y = waist_cut_y(row, h, mode) if mode in ("lower", "upper") else h // 2
    cv2.line(canvas, (0, cut_y), (w, cut_y), (80, 80, 80), 3, cv2.LINE_AA)
    cv2.line(canvas, (0, int(0.94 * h)), (w, int(0.94 * h)), (70, 70, 70), 3, cv2.LINE_AA)
    draw_skeleton(canvas, points, confidence, CONNECTIONS)
    cv2.putText(canvas, title, (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def render(video_path: Path, landmarks_path: Path, output_dir: Path):
    metadata = json.loads(landmarks_path.read_text())
    rows = metadata["data"]
    neutral = min(rows, key=lambda r: abs(r["time_seconds"] - 10.0))
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or metadata["fps"]
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    names = {
        "lower": "lower_body_only_silent.mp4",
        "upper": "upper_body_only_silent.mp4",
        "full": "full_skeleton_silent.mp4",
        "original": "skeleton_on_original_silent.mp4",
        "comparison": "motion_separation_2x2_silent.mp4",
    }
    writers = {key: cv2.VideoWriter(str(output_dir / name), fourcc, fps, (width, height))
               for key, name in names.items() if key != "comparison"}
    comparison = cv2.VideoWriter(str(output_dir / names["comparison"]), fourcc, fps, (width, height))
    index = 0
    while True:
        ok, source = cap.read()
        if not ok:
            break
        row = rows[min(index, len(rows) - 1)]
        lower = panel(row, neutral, source, "lower", "LOWER BODY MOTION ONLY")
        upper = panel(row, neutral, source, "upper", "UPPER BODY MOTION ONLY")
        full = panel(row, neutral, source, "full", "FULL SKELETON")
        original = panel(row, neutral, source, "original", "SKELETON ON ORIGINAL")
        writers["lower"].write(lower); writers["upper"].write(upper)
        writers["full"].write(full); writers["original"].write(original)
        half_w, half_h = width // 2, height // 2
        grid = np.zeros((height, width, 3), dtype=np.uint8)
        for img, x, y in ((lower, 0, 0), (upper, half_w, 0), (full, 0, half_h), (original, half_w, half_h)):
            small = cv2.resize(img, (half_w, half_h), interpolation=cv2.INTER_AREA)
            grid[y:y + half_h, x:x + half_w] = small
        comparison.write(grid)
        index += 1
    cap.release()
    for writer in writers.values(): writer.release()
    comparison.release()


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: render_motion_separation.py VIDEO LANDMARKS_JSON OUTPUT_DIR")
    render(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))

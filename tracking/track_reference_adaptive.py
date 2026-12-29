from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from app import MODEL_PATH, detect_points, draw_pose, foot_angle


def enhance_crop(crop: np.ndarray) -> np.ndarray:
    """Increase local contrast without changing the dancer's geometry."""
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def map_points(points, x0, y0, crop_w, crop_h, width, height):
    return {name: ((x0 + p[0] * crop_w) / width, (y0 + p[1] * crop_h) / height)
            for name, p in points.items()}


def mean_confidence(confidence):
    return float(np.mean(list(confidence.values()))) if confidence else 0.0


def track(video_path: Path, output_path: Path, json_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    # Center-locked crop excludes most of the crowd while retaining the
    # selected dancer's raised arms and feet.
    rx0, ry0, rx1, ry1 = 0.34, 0.12, 0.70, 0.98
    x0, y0, x1, y1 = int(rx0 * width), int(ry0 * height), int(rx1 * width), int(ry1 * height)
    crop_w, crop_h = x1 - x0, y1 - y0
    rows = []
    previous = None
    velocity = {}
    missing = 0

    # IMAGE mode deliberately re-detects each frame. VIDEO mode's internal
    # temporal tracker was contributing to the lag during fast movement.
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.35,
        min_pose_presence_confidence=0.35,
        min_tracking_confidence=0.35,
        output_segmentation_masks=False,
    )

    with vision.PoseLandmarker.create_from_options(options) as pose:
        frame_no = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            crop = enhance_crop(frame[y0:y1, x0:x1])
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            result = pose.detect(image)
            raw_points, confidence = detect_points(result) if result.pose_landmarks else ({}, {})
            candidate = map_points(raw_points, x0, y0, crop_w, crop_h, width, height) if raw_points else None
            overall = mean_confidence(confidence)
            tracked = bool(candidate)

            if candidate and previous:
                # Compare the new anchor to the predicted anchor. Large motion
                # is expected in dance and should increase trust in the new
                # measurement instead of making the skeleton trail behind.
                anchor_name = "waist" if "waist" in candidate else "head"
                new_anchor = np.array(candidate[anchor_name], dtype=float)
                old_anchor = np.array(previous[anchor_name], dtype=float)
                predicted_anchor = old_anchor + np.array(velocity.get(anchor_name, (0.0, 0.0)))
                motion = float(np.linalg.norm(new_anchor - old_anchor))
                prediction_error = float(np.linalg.norm(new_anchor - predicted_anchor))
                trust_new = 0.88 if motion > 0.018 or prediction_error > 0.018 else 0.72
                if overall < 0.45:
                    trust_new *= 0.70
                for name, xy in candidate.items():
                    if name not in previous:
                        continue
                    old = np.array(previous[name], dtype=float)
                    new = np.array(xy, dtype=float)
                    velocity[name] = tuple(0.65 * np.array(velocity.get(name, (0.0, 0.0))) + 0.35 * (new - old))
                    smoothed = (1.0 - trust_new) * old + trust_new * new
                    candidate[name] = (float(smoothed[0]), float(smoothed[1]))
            elif not candidate and previous and missing < 3:
                # Short occlusions: advance the last known pose instead of
                # freezing it in place.
                candidate = {name: tuple(np.array(xy) + np.array(velocity.get(name, (0.0, 0.0))))
                             for name, xy in previous.items()}
                confidence = {name: 0.0 for name in candidate}
                tracked = False
                missing += 1
            elif candidate:
                velocity = {name: (0.0, 0.0) for name in candidate}
                missing = 0
            else:
                candidate = previous or {}
                confidence = {name: 0.0 for name in candidate}
                tracked = False
                missing += 1

            if candidate:
                previous = candidate.copy()
            frame = draw_pose(frame, candidate, confidence)
            cv2.putText(frame, f"adaptive reference lock confidence: {overall:.2f}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(frame)
            rows.append({"frame": frame_no, "time_seconds": frame_no / fps,
                         "tracked": tracked, "overall_confidence": overall,
                         "left_foot_angle_degrees": foot_angle(candidate, "left"),
                         "right_foot_angle_degrees": foot_angle(candidate, "right"),
                         "points": {k: {"x": v[0], "y": v[1], "confidence": confidence.get(k, 0.0)}
                                    for k, v in candidate.items()}})
            frame_no += 1

    cap.release(); writer.release()
    json_path.write_text(json.dumps({"fps": fps, "frames": frame_no, "width": width,
                                     "height": height, "roi": [rx0, ry0, rx1, ry1], "data": rows}, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: track_reference_adaptive.py VIDEO OUTPUT_VIDEO OUTPUT_JSON")
    track(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))

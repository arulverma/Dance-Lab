from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from track_reference_pose import MODEL_PATH, detect_points, draw_pose, foot_angle


def track(video_path: Path, output_path: Path, json_path: Path, previous_weight: float = 0.65,
          roi: tuple[float, float, float, float] = (0.18, 0.05, 0.82, 1.0)):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    # Reference image identifies the central dancer; this fixed ROI excludes
    # the nearest crowd members and deliberately never re-centers on them.
    # Keep the detector centered on the selected dancer's torso. The wider
    # crop allowed raised arms from adjacent dancers to be fused into the
    # target pose near the end of the clip.
    rx0, ry0, rx1, ry1 = roi
    rows, previous = [], {}
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=0.40, min_pose_presence_confidence=0.40,
        min_tracking_confidence=0.40, output_segmentation_masks=False)
    with vision.PoseLandmarker.create_from_options(options) as pose:
        frame_no = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            x0, y0, x1, y1 = int(rx0 * width), int(ry0 * height), int(rx1 * width), int(ry1 * height)
            crop = frame[y0:y1, x0:x1]
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            result = pose.detect_for_video(image, int(frame_no * 1000 / fps))
            points, confidence = (detect_points(result) if result.pose_landmarks else ({}, {}))
            if points:
                cw, ch = x1 - x0, y1 - y0
                points = {name: ((x0 + p[0] * cw) / width, (y0 + p[1] * ch) / height)
                          for name, p in points.items()}
                if previous:
                    # Occlusion-aware landmark gating. Hands and feet are
                    # often hidden briefly during choreography; accepting a
                    # low-confidence replacement can make the pose jump to a
                    # nearby limb or background person. Hold the last reliable
                    # point for those landmarks while allowing shoulders to
                    # react to fast hits with a lower threshold.
                    for name in list(points):
                        threshold = 0.25
                        if any(token in name for token in ("wrist", "index", "pinky", "thumb")):
                            threshold = 0.45
                        elif any(token in name for token in ("ankle", "heel", "toe")):
                            threshold = 0.32
                        if name in previous and confidence.get(name, 0.0) < threshold:
                            points[name] = previous[name]
                            confidence[name] = 0.0
                    for name, p in points.items():
                        if name in previous:
                            points[name] = tuple(previous_weight * previous[name][i] + (1.0 - previous_weight) * p[i]
                                                 for i in (0, 1))
                previous = points.copy()
                tracked = True
            else:
                points, confidence, tracked = previous.copy(), {name: 0.0 for name in previous}, False
            frame = draw_pose(frame, points, confidence)
            overall = float(np.mean(list(confidence.values()))) if confidence else 0.0
            cv2.putText(frame, f"fixed reference lock confidence: {overall:.2f}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(frame)
            rows.append({"frame": frame_no, "time_seconds": frame_no / fps, "tracked": tracked,
                         "overall_confidence": overall,
                         "left_foot_angle_degrees": foot_angle(points, "left"),
                         "right_foot_angle_degrees": foot_angle(points, "right"),
                         "points": {k: {"x": v[0], "y": v[1], "confidence": confidence[k]}
                                    for k, v in points.items()}})
            frame_no += 1
    cap.release(); writer.release()
    json_path.write_text(json.dumps({"fps": fps, "frames": frame_no, "width": width,
                                     "height": height, "roi": [rx0, ry0, rx1, ry1], "data": rows}, indent=2))


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5, 9):
        raise SystemExit("usage: track_reference_fixed.py VIDEO OUTPUT_VIDEO OUTPUT_JSON [PREVIOUS_WEIGHT [RX0 RY0 RX1 RY1]]")
    previous_weight = float(sys.argv[4]) if len(sys.argv) == 5 else 0.65
    roi = tuple(float(v) for v in sys.argv[5:9]) if len(sys.argv) == 9 else (0.18, 0.05, 0.82, 1.0)
    track(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), previous_weight, roi)

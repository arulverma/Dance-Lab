from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from track_reference_locked import make_options, score_candidates
from track_reference_pose import MODEL_PATH, bbox_from_points, detect_points, draw_pose, foot_angle


def init_features(gray, bbox):
    x0, y0, x1, y1 = bbox
    mask = np.zeros_like(gray)
    mask[max(0, y0):min(gray.shape[0], y1), max(0, x0):min(gray.shape[1], x1)] = 255
    return cv2.goodFeaturesToTrack(gray, maxCorners=120, qualityLevel=0.01, minDistance=7, mask=mask)


def track(video_path: Path, reference_path: Path, output_path: Path, json_path: Path):
    reference = cv2.imread(str(reference_path))
    ref_hist = cv2.calcHist([cv2.cvtColor(reference, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(ref_hist, ref_hist)
    sift = cv2.SIFT_create(nfeatures=400)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    seed = None
    with vision.PoseLandmarker.create_from_options(make_options()) as pose:
        frame_no = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = pose.detect_for_video(image, int(frame_no * 1000 / fps))
            scored = score_candidates(frame, result, reference, ref_hist, sift)
            if scored and scored[0][1] >= 0.80 and scored[0][3] >= 0.68:
                seed = (frame_no, scored[0][4], scored[0][5], scored[0][6], scored[0][7])
                break
            frame_no += 1
    cap.release()
    if seed is None:
        raise RuntimeError("Could not find a reliable reference match.")

    cap = cv2.VideoCapture(str(video_path))
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    seed_frame, seed_points, seed_conf, bbox, anchor = seed
    prev_gray, features, previous_points = None, None, {}
    rows = []

    with vision.PoseLandmarker.create_from_options(make_options()) as pose:
        frame_no = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            tracked = False
            if frame_no < seed_frame:
                points, confidence = {}, {}
            elif frame_no == seed_frame:
                points, confidence = seed_points, seed_conf
                previous_points = points.copy()
                prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                features = init_features(prev_gray, bbox)
                tracked = True
            else:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if features is not None and len(features) >= 6:
                    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, features, None)
                    good_old = features[status == 1]
                    good_new = next_pts[status == 1]
                    if len(good_new) >= 6:
                        shifts = good_new - good_old
                        dx, dy = np.median(shifts, axis=0)
                        # Reject implausible global jumps instead of handing off.
                        if abs(dx) < width * 0.08 and abs(dy) < height * 0.08:
                            x0, y0, x1, y1 = bbox
                            bbox = (int(max(0, min(width - 1, x0 + dx))),
                                    int(max(0, min(height - 1, y0 + dy))),
                                    int(max(1, min(width, x1 + dx))),
                                    int(max(1, min(height, y1 + dy))))
                        features = good_new.reshape(-1, 1, 2)
                if features is None or len(features) < 6:
                    features = init_features(gray, bbox)

                x0, y0, x1, y1 = bbox
                pad_x, pad_y = int((x1 - x0) * 0.18), int((y1 - y0) * 0.12)
                cx0, cy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
                cx1, cy1 = min(width, x1 + pad_x), min(height, y1 + pad_y)
                crop = frame[cy0:cy1, cx0:cx1]
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                result = pose.detect_for_video(image, int(frame_no * 1000 / fps))
                points, confidence = (detect_points(result) if result.pose_landmarks else ({}, {}))
                if points:
                    cw, ch = max(1, cx1 - cx0), max(1, cy1 - cy0)
                    points = {name: ((cx0 + p[0] * cw) / width, (cy0 + p[1] * ch) / height)
                              for name, p in points.items()}
                    current_anchor = points.get("waist") or points.get("head")
                    if current_anchor and previous_points:
                        px = np.mean([p[0] for p in previous_points.values()])
                        py = np.mean([p[1] for p in previous_points.values()])
                        if np.hypot(current_anchor[0] - px, current_anchor[1] - py) < 0.16:
                            previous_points = points.copy()
                            tracked = True
                if not tracked:
                    points, confidence = previous_points.copy(), {name: 0.0 for name in previous_points}
                prev_gray = gray

            frame = draw_pose(frame, points, confidence)
            overall = float(np.mean(list(confidence.values()))) if confidence else 0.0
            cv2.putText(frame, f"reference flow lock confidence: {overall:.2f}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(frame)
            rows.append({"frame": frame_no, "time_seconds": frame_no / fps, "tracked": tracked,
                         "overall_confidence": overall,
                         "left_foot_angle_degrees": foot_angle(points, "left"),
                         "right_foot_angle_degrees": foot_angle(points, "right"),
                         "points": {k: {"x": v[0], "y": v[1], "confidence": confidence[k]}
                                    for k, v in points.items()}})
            frame_no += 1
    cap.release()
    writer.release()
    json_path.write_text(json.dumps({"fps": fps, "frames": frame_no, "seed_frame": seed_frame,
                                     "seed_time_seconds": seed_frame / fps, "width": width,
                                     "height": height, "data": rows}, indent=2))
    print(f"seed frame: {seed_frame} ({seed_frame / fps:.2f}s)")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("usage: track_reference_flow.py VIDEO REFERENCE OUTPUT_VIDEO OUTPUT_JSON")
    track(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))

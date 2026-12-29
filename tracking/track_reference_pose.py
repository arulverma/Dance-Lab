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


def bbox_from_points(points, width, height):
    xs = [p[0] for p in points.values()]
    ys = [p[1] for p in points.values()]
    if not xs:
        return None
    x0, x1 = max(0, int(min(xs) * width)), min(width, int(max(xs) * width))
    y0, y1 = max(0, int(min(ys) * height)), min(height, int(max(ys) * height))
    pad_x, pad_y = max(12, int((x1 - x0) * 0.16)), max(12, int((y1 - y0) * 0.10))
    return max(0, x0 - pad_x), max(0, y0 - pad_y), min(width, x1 + pad_x), min(height, y1 + pad_y)


def crop_for_bbox(frame, bbox):
    x0, y0, x1, y1 = bbox
    return frame[y0:y1, x0:x1]


def hsv_hist(image):
    if image is None or image.size == 0:
        return None
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


def histogram_similarity(a, b):
    if a is None or b is None:
        return 0.0
    # Correlation is in [-1, 1]; map to [0, 1].
    return float(np.clip((cv2.compareHist(a, b, cv2.HISTCMP_CORREL) + 1) / 2, 0, 1))


def sift_similarity(reference, candidate, sift):
    if reference is None or candidate is None or reference.size == 0 or candidate.size == 0:
        return 0.0
    ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    cand_gray = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY)
    _, ref_desc = sift.detectAndCompute(ref_gray, None)
    _, cand_desc = sift.detectAndCompute(cand_gray, None)
    if ref_desc is None or cand_desc is None or len(ref_desc) < 2 or len(cand_desc) < 2:
        return 0.0
    matches = cv2.BFMatcher().knnMatch(ref_desc, cand_desc, k=2)
    good = [m for m, n in matches if m.distance < 0.72 * n.distance]
    return float(np.clip(len(good) / 18.0, 0, 1))


def candidate_poses(result, width, height):
    for index in range(len(result.pose_landmarks or [])):
        points, confidence = detect_points(result, index)
        bbox = bbox_from_points(points, width, height)
        if bbox and confidence:
            yield points, confidence, bbox


def track(input_path: Path, reference_path: Path, output_path: Path, json_path: Path):
    reference = cv2.imread(str(reference_path))
    if reference is None:
        raise RuntimeError(f"Could not read reference image: {reference_path}")
    ref_hist = hsv_hist(reference)
    sift = cv2.SIFT_create(nfeatures=400)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    rows, previous_points, previous_bbox, previous_anchor = [], {}, None, None

    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=6,
        min_pose_detection_confidence=0.45,
        min_pose_presence_confidence=0.45,
        min_tracking_confidence=0.45,
        output_segmentation_masks=False,
    )

    with vision.PoseLandmarker.create_from_options(options) as pose:
        frame_no = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = pose.detect_for_video(image, int(frame_no * 1000 / fps))
            candidates = list(candidate_poses(result, width, height))
            scored = []
            for points, confidence, bbox in candidates:
                crop = crop_for_bbox(frame, bbox)
                appearance = 0.62 * histogram_similarity(ref_hist, hsv_hist(crop))
                appearance += 0.38 * sift_similarity(reference, crop, sift)
                anchor = points.get("waist") or points.get("head")
                continuity = 0.0
                if previous_anchor and anchor:
                    diagonal = max(0.25, np.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1]) / max(width, height))
                    distance = np.hypot(anchor[0] - previous_anchor[0], anchor[1] - previous_anchor[1])
                    continuity = float(np.clip(1 - distance / (diagonal * 1.8), 0, 1))
                confidence_score = float(np.mean(list(confidence.values())))
                score = (0.58 * appearance + 0.27 * continuity + 0.15 * confidence_score)
                scored.append((score, points, confidence, bbox, anchor, appearance))

            selected = None
            if scored:
                scored.sort(key=lambda item: item[0], reverse=True)
                best = scored[0]
                # Once locked, a candidate needs either strong appearance or
                # continuity. This blocks a crowd member from taking over.
                accept = (previous_anchor is None or best[5] >= 0.48 or best[0] >= 0.58)
                if accept:
                    selected = best

            if selected:
                _, points, confidence, bbox, anchor, _ = selected
                if previous_points:
                    for name, xy in points.items():
                        if name in previous_points:
                            points[name] = tuple(0.65 * previous_points[name][i] + 0.35 * xy[i] for i in (0, 1))
                previous_points, previous_bbox, previous_anchor = points.copy(), bbox, anchor
            else:
                points = previous_points.copy()
                confidence = {name: 0.0 for name in points}

            frame = draw_pose(frame, points, confidence)
            overall = float(np.mean(list(confidence.values()))) if confidence else 0.0
            cv2.putText(frame, f"reference lock confidence: {overall:.2f}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(frame)
            rows.append({"frame": frame_no, "time_seconds": frame_no / fps,
                         "overall_confidence": overall,
                         "left_foot_angle_degrees": foot_angle(points, "left"),
                         "right_foot_angle_degrees": foot_angle(points, "right"),
                         "tracked": bool(selected),
                         "points": {k: {"x": v[0], "y": v[1], "confidence": confidence[k]}
                                    for k, v in points.items()}})
            frame_no += 1
    cap.release()
    writer.release()
    json_path.write_text(json.dumps({"fps": fps, "frames": frame_no, "width": width,
                                     "height": height, "data": rows}, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("usage: track_reference_pose.py VIDEO REFERENCE OUTPUT_VIDEO OUTPUT_JSON")
    track(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))

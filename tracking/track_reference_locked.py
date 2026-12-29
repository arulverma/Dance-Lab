from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from track_reference_pose import (
    MODEL_PATH, bbox_from_points, candidate_poses, crop_for_bbox, detect_points, histogram_similarity,
    hsv_hist, sift_similarity, draw_pose, foot_angle,
)


def make_options():
    return vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO, num_poses=6,
        min_pose_detection_confidence=0.45,
        min_pose_presence_confidence=0.45,
        min_tracking_confidence=0.45,
        output_segmentation_masks=False,
    )


def score_candidates(frame, result, reference, ref_hist, sift, previous_anchor=None):
    height, width = frame.shape[:2]
    scored = []
    for points, confidence, bbox in candidate_poses(result, width, height):
        crop = crop_for_bbox(frame, bbox)
        cap_score = cap_similarity(reference, crop)
        appearance = 0.40 * histogram_similarity(ref_hist, hsv_hist(crop))
        appearance += 0.25 * sift_similarity(reference, crop, sift)
        appearance += 0.35 * cap_score
        anchor = points.get("waist") or points.get("head")
        continuity = 0.0
        if previous_anchor and anchor:
            distance = np.hypot(anchor[0] - previous_anchor[0], anchor[1] - previous_anchor[1])
            continuity = float(np.clip(1 - distance / 0.18, 0, 1))
        pose_conf = float(np.mean(list(confidence.values())))
        total = 0.58 * appearance + 0.27 * continuity + 0.15 * pose_conf
        scored.append((total, appearance, continuity, cap_score, points, confidence, bbox, anchor))
    return sorted(scored, key=lambda x: x[0], reverse=True)


def cap_similarity(reference, candidate):
    """Compare the bright, low-saturation cap region from the reference."""
    if reference is None or candidate is None or reference.size == 0 or candidate.size == 0:
        return 0.0
    ref_top = cv2.resize(reference[: max(1, reference.shape[0] // 3)], (96, 96))
    cand_top = cv2.resize(candidate[: max(1, candidate.shape[0] // 3)], (96, 96))
    ref_hsv = cv2.cvtColor(ref_top, cv2.COLOR_BGR2HSV)
    cand_hsv = cv2.cvtColor(cand_top, cv2.COLOR_BGR2HSV)
    ref_bright = float(np.mean((ref_hsv[:, :, 2] > 150) & (ref_hsv[:, :, 1] < 100)))
    cand_bright = float(np.mean((cand_hsv[:, :, 2] > 150) & (cand_hsv[:, :, 1] < 100)))
    brightness_match = float(np.clip(1 - abs(ref_bright - cand_bright) / 0.30, 0, 1))
    return brightness_match


def track(video_path: Path, reference_path: Path, output_path: Path, json_path: Path):
    reference = cv2.imread(str(reference_path))
    if reference is None:
        raise RuntimeError("Could not read reference image")
    ref_hist, sift = hsv_hist(reference), cv2.SIFT_create(nfeatures=400)

    # Pass 1: find the first frame where the reference identity has a strong
    # pose candidate. This avoids initializing on a crowd member while the
    # target is crouched or partially hidden.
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
            result = pose.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                      data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), int(frame_no * 1000 / fps))
            scored = score_candidates(frame, result, reference, ref_hist, sift)
            if scored and scored[0][1] >= 0.80 and scored[0][3] >= 0.68:
                seed = (frame_no, scored[0][4], scored[0][5], scored[0][6], scored[0][7])
                break
            frame_no += 1
    cap.release()
    if seed is None:
        raise RuntimeError("The reference dancer could not be identified in the video.")

    cap = cv2.VideoCapture(str(video_path))
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    rows, previous_points = [], {}
    seed_frame, seed_points, seed_conf, seed_bbox, seed_anchor = seed
    previous_anchor = seed_anchor
    previous_bbox = seed_bbox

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
                tracked = True
            else:
                bx0, by0, bx1, by1 = previous_bbox
                bw, bh = max(40, bx1 - bx0), max(40, by1 - by0)
                pad = 0.15
                cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
                crop_x0, crop_y0 = max(0, int(cx - bw * (0.5 + pad))), max(0, int(cy - bh * (0.5 + pad)))
                crop_x1, crop_y1 = min(width, int(cx + bw * (0.5 + pad))), min(height, int(cy + bh * (0.5 + pad)))
                crop = frame[crop_y0:crop_y1, crop_x0:crop_x1]
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                result = pose.detect_for_video(image, int(frame_no * 1000 / fps))
                points, confidence = (detect_points(result) if result.pose_landmarks else ({}, {}))
                if points:
                    crop_w, crop_h = max(1, crop_x1 - crop_x0), max(1, crop_y1 - crop_y0)
                    points = {name: ((crop_x0 + p[0] * crop_w) / width,
                                    (crop_y0 + p[1] * crop_h) / height)
                              for name, p in points.items()}
                    bbox = bbox_from_points(points, width, height)
                    anchor = points.get("waist") or points.get("head")
                    crop_candidate = crop_for_bbox(frame, bbox) if bbox else None
                    cap_score = cap_similarity(reference, crop_candidate)
                    appearance = (0.40 * histogram_similarity(ref_hist, hsv_hist(crop_candidate)) +
                                  0.25 * sift_similarity(reference, crop_candidate, sift) +
                                  0.35 * cap_score)
                    continuity = (float(np.clip(1 - np.hypot(anchor[0] - previous_anchor[0],
                                                            anchor[1] - previous_anchor[1]) / 0.18, 0, 1))
                                  if anchor and previous_anchor else 0.0)
                    if anchor and bbox and continuity >= 0.15 and cap_score >= 0.60:
                        previous_anchor, previous_bbox = anchor, bbox
                        tracked = True
                    else:
                        points, confidence = previous_points.copy(), {k: 0.0 for k in previous_points}
                else:
                    points, confidence = previous_points.copy(), {k: 0.0 for k in previous_points}

            if tracked and previous_points:
                for name, xy in points.items():
                    if name in previous_points:
                        points[name] = tuple(0.65 * previous_points[name][i] + 0.35 * xy[i] for i in (0, 1))
            if tracked:
                previous_points = points.copy()
            frame = draw_pose(frame, points, confidence)
            overall = float(np.mean(list(confidence.values()))) if confidence else 0.0
            cv2.putText(frame, f"reference lock confidence: {overall:.2f}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(frame)
            rows.append({"frame": frame_no, "time_seconds": frame_no / fps,
                         "tracked": tracked, "overall_confidence": overall,
                         "left_foot_angle_degrees": foot_angle(points, "left"),
                         "right_foot_angle_degrees": foot_angle(points, "right"),
                         "points": {k: {"x": v[0], "y": v[1], "confidence": confidence[k]}
                                    for k, v in points.items()}})
            frame_no += 1
    cap.release()
    writer.release()
    json_path.write_text(json.dumps({"fps": fps, "frames": frame_no,
                                     "seed_frame": seed_frame, "seed_time_seconds": seed_frame / fps,
                                     "width": width, "height": height, "data": rows}, indent=2))
    print(f"seed frame: {seed_frame} ({seed_frame / fps:.2f}s)")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("usage: track_reference_locked.py VIDEO REFERENCE OUTPUT_VIDEO OUTPUT_JSON")
    track(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))

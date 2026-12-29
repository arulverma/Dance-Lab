from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tracking"))
from app import MODEL_PATH


BODY_SEGMENTS = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("left_ankle", "left_toe"), ("right_ankle", "right_toe"),
    ("left_wrist", "left_index"), ("left_wrist", "left_pinky"),
    ("left_wrist", "left_thumb"), ("right_wrist", "right_index"),
    ("right_wrist", "right_pinky"), ("right_wrist", "right_thumb"),
]


def pose_envelope(row, width, height):
    points = row["points"]
    guide = np.zeros((height, width), dtype=np.uint8)

    def xy(name):
        p = points.get(name)
        return None if p is None else (int(p["x"] * width), int(p["y"] * height))

    shoulders = [xy("left_shoulder"), xy("right_shoulder")]
    hips = [xy("left_hip"), xy("right_hip")]
    valid = [p for p in shoulders + hips if p]
    if len(valid) >= 3:
        # Fill the torso, then expand it enough to retain the loose jersey.
        cv2.fillConvexPoly(guide, np.array(valid, dtype=np.int32), 255)

    shoulder_width = 120
    if len(shoulders) == 2:
        shoulder_width = max(80, int(np.hypot(shoulders[0][0] - shoulders[1][0],
                                                shoulders[0][1] - shoulders[1][1]) * 0.42))
    limb_width = max(38, int(shoulder_width * 0.42))
    leg_width = max(52, int(shoulder_width * 0.58))
    for a, b in BODY_SEGMENTS:
        p1, p2 = xy(a), xy(b)
        if not p1 or not p2:
            continue
        width_px = leg_width if "knee" in a or "ankle" in a else limb_width
        cv2.line(guide, p1, p2, 255, width_px, cv2.LINE_AA)
    head = xy("head")
    if head:
        cv2.circle(guide, head, max(52, int(shoulder_width * 0.50)), 255, -1, cv2.LINE_AA)

    # A modest dilation preserves garment edges without allowing an adjacent
    # person to enter the mask through the broad detector crop.
    guide = cv2.dilate(guide, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51)))
    return guide.astype(np.float32) / 255.0


def refine(input_path: Path, base_path: Path, landmarks_path: Path, output_path: Path):
    source = cv2.VideoCapture(str(input_path))
    base = cv2.VideoCapture(str(base_path))
    if not source.isOpened() or not base.isOpened():
        raise RuntimeError("Could not open source or base isolated video")
    fps = source.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(source.get(cv2.CAP_PROP_FRAME_WIDTH)), int(source.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    rows = json.loads(landmarks_path.read_text())["data"]
    row_index = 0
    x0, y0, x1, y1 = int(0.34 * width), int(0.12 * height), int(0.70 * width), int(0.98 * height)
    crop_w, crop_h = x1 - x0, y1 - y0
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=0.40, min_pose_presence_confidence=0.40,
        min_tracking_confidence=0.40, output_segmentation_masks=True)

    with vision.PoseLandmarker.create_from_options(options) as pose:
        frame_no = 0
        while True:
            ok_src, frame = source.read()
            ok_base, isolated = base.read()
            if not ok_src or not ok_base:
                break
            row = rows[min(row_index, len(rows) - 1)]
            # Keep the previous isolated result before the problematic interval.
            if row["time_seconds"] < 26.0:
                writer.write(isolated)
                frame_no += 1; row_index += 1
                continue

            crop = frame[y0:y1, x0:x1]
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            result = pose.detect_for_video(image, int(frame_no * 1000 / fps))
            if result.segmentation_masks:
                raw = result.segmentation_masks[0].numpy_view().squeeze()
                raw = cv2.resize(raw, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
                full_raw = np.zeros((height, width), dtype=np.float32)
                full_raw[y0:y1, x0:x1] = np.clip((raw - 0.12) / 0.42, 0, 1)
                envelope = pose_envelope(row, width, height)
                # For this heavily overlapping section, the pose-guided
                # envelope is the authority. Raw segmentation was retaining
                # the person directly behind the dancer and dropping parts of
                # the selected dancer's dark clothing.
                if 26.0 <= row["time_seconds"] <= 28.5:
                    # Manual exclusion for the overlapping background dancer's
                    # head/left side, keyed to this short interval.
                    envelope[:850, :500] = 0.0
                    cut_x = int(np.interp(row["time_seconds"], [26.0, 28.5], [450, 430]))
                    envelope[850:1380, :cut_x] = 0.0
                alpha = cv2.GaussianBlur(envelope, (0, 0), 1.5)[..., None]
                background = np.full_like(frame, (18, 18, 18), dtype=np.float32)
                writer.write(np.clip(frame.astype(np.float32) * alpha + background * (1 - alpha), 0, 255).astype(np.uint8))
            else:
                writer.write(isolated)
            frame_no += 1; row_index += 1

    source.release(); base.release(); writer.release()


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("usage: refine_late_mask.py SOURCE BASE_ISOLATED LANDMARKS_JSON OUTPUT")
    refine(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from PIL import Image
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "pose_landmarker_full.task"

# The body points requested for the first dance-analysis pass.
POINTS = {
    "head": "head",
    "left_shoulder": "left_shoulder",
    "right_shoulder": "right_shoulder",
    "left_elbow": "left_elbow",
    "right_elbow": "right_elbow",
    "left_wrist": "left_wrist",
    "right_wrist": "right_wrist",
    "waist": "waist",
    "left_knee": "left_knee",
    "right_knee": "right_knee",
    "left_foot": "left_foot",
    "right_foot": "right_foot",
}

LANDMARKS = {
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    # MediaPipe Pose provides coarse hand-tip proxies, not full finger joints.
    "left_pinky": 17, "right_pinky": 18,
    "left_index": 19, "right_index": 20,
    "left_thumb": 21, "right_thumb": 22,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
    "left_heel": 29, "right_heel": 30,
    "left_toe": 31, "right_toe": 32,
    "nose": 0, "left_ear": 7, "right_ear": 8,
}

CONNECTIONS = [
    ("head", "left_shoulder"), ("head", "right_shoulder"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_wrist", "left_index"), ("left_wrist", "left_pinky"), ("left_wrist", "left_thumb"),
    ("right_wrist", "right_index"), ("right_wrist", "right_pinky"), ("right_wrist", "right_thumb"),
    ("left_shoulder", "waist"), ("right_shoulder", "waist"),
    ("left_hip", "right_hip"),
    ("waist", "left_knee"), ("waist", "right_knee"),
    ("left_knee", "left_ankle"), ("right_knee", "right_ankle"),
    ("left_ankle", "left_heel"), ("right_ankle", "right_heel"),
    # Use one straight heel-to-toe axis. Drawing ankle-to-heel and
    # ankle-to-toe simultaneously makes the foot look triangular.
    ("left_heel", "left_toe"), ("right_heel", "right_toe"),
]


def midpoint(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def detect_points(result, pose_index: int = 0) -> tuple[dict, dict]:
    """Return normalized points and confidence in the 0..1 range."""
    if not result.pose_landmarks:
        return {}, {}
    lm = result.pose_landmarks[pose_index]

    def point(name: str):
        x = float(lm[LANDMARKS[name]].x)
        y = float(lm[LANDMARKS[name]].y)
        landmark = lm[LANDMARKS[name]]
        confidence = float(getattr(landmark, "visibility", 0.0) or getattr(landmark, "presence", 0.0))
        return (x, y), max(0.0, min(1.0, confidence))

    raw = {name: point(name) for name in LANDMARKS}
    points, confidence = {}, {}
    for name in ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                 "left_wrist", "right_wrist", "left_knee", "right_knee",
                 "left_pinky", "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb",
                 "left_ankle", "right_ankle", "left_heel", "right_heel",
                 "left_toe", "right_toe"):
        points[name], confidence[name] = raw[name]

    points["left_hip"], confidence["left_hip"] = raw["left_hip"]
    points["right_hip"], confidence["right_hip"] = raw["right_hip"]
    points["waist"] = midpoint(points["left_hip"], points["right_hip"])
    confidence["waist"] = min(confidence["left_hip"], confidence["right_hip"])
    head_candidates = [raw["nose"], raw["left_ear"], raw["right_ear"]]
    head_xy = tuple(float(np.mean([p[0][axis] for p in head_candidates])) for axis in (0, 1))
    points["head"] = head_xy
    confidence["head"] = float(np.mean([p[1] for p in head_candidates]))
    return points, confidence


def pose_anchor(points: dict) -> tuple[float, float] | None:
    return points.get("waist") or points.get("head")


def foot_angle(points: dict, side: str) -> float | None:
    ankle, toe = points.get(f"{side}_ankle"), points.get(f"{side}_toe")
    if not ankle or not toe:
        return None
    # Degrees relative to the horizontal image axis; positive points downward.
    return float(np.degrees(np.arctan2(toe[1] - ankle[1], toe[0] - ankle[0])))


def draw_pose(frame, points, confidence, smoothing=0.65):
    h, w = frame.shape[:2]
    colors = {
        "head": (255, 180, 0), "left_wrist": (0, 220, 255), "right_wrist": (0, 220, 255),
        "left_foot": (255, 0, 180), "right_foot": (255, 0, 180),
    }
    for a, b in CONNECTIONS:
        if a in points and b in points:
            pa = (int(points[a][0] * w), int(points[a][1] * h))
            pb = (int(points[b][0] * w), int(points[b][1] * h))
            strength = min(confidence.get(a, 0), confidence.get(b, 0))
            cv2.line(frame, pa, pb, (60, int(80 + 175 * strength), 60), 3, cv2.LINE_AA)
    for name, xy in points.items():
        p = (int(xy[0] * w), int(xy[1] * h))
        c = colors.get(name, (40, 220, 80))
        radius = 7 if confidence.get(name, 0) >= 0.5 else 5
        cv2.circle(frame, p, radius, c, -1, cv2.LINE_AA)
        cv2.circle(frame, p, radius + 2, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"{name} {confidence.get(name, 0):.2f}", (p[0] + 8, p[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def process_video(input_path: Path, output_path: Path, min_detection: float, smoothing: float,
                  initial_box: tuple[float, float, float, float]):
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError("Could not open the uploaded video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    rows, previous = [], {}
    x0, y0, x1, y1 = initial_box
    search_box = [x0 * width, y0 * height, x1 * width, y1 * height]
    previous_anchor = None
    lost_frames = 0

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing pose model: {MODEL_PATH}")
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=min_detection,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )
    with vision.PoseLandmarker.create_from_options(options) as pose:
        frame_no = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # Only expose the selected dancer's moving search region to pose
            # estimation. The region is updated only after an identity-safe
            # motion check; it never re-identifies a different dancer.
            bx0, by0, bx1, by1 = search_box
            bw, bh = max(40, bx1 - bx0), max(40, by1 - by0)
            pad = min(0.75, 0.35 + lost_frames * 0.05)
            cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
            crop_x0, crop_y0 = max(0, int(cx - bw * (0.5 + pad))), max(0, int(cy - bh * (0.5 + pad)))
            crop_x1, crop_y1 = min(width, int(cx + bw * (0.5 + pad))), min(height, int(cy + bh * (0.5 + pad)))
            crop = frame[crop_y0:crop_y1, crop_x0:crop_x1]
            timestamp_ms = int(frame_no * 1000 / fps)
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            result = pose.detect_for_video(image, timestamp_ms)
            current, confidence = detect_points(result)
            if current:
                # Convert crop-normalized coordinates back to full-frame coordinates.
                crop_w, crop_h = max(1, crop_x1 - crop_x0), max(1, crop_y1 - crop_y0)
                current = {name: ((crop_x0 + point[0] * crop_w) / width,
                                  (crop_y0 + point[1] * crop_h) / height)
                           for name, point in current.items()}
                candidate_anchor = pose_anchor(current)
                motion_ok = (candidate_anchor is not None and
                             (previous_anchor is None or
                              float(np.hypot(candidate_anchor[0] - previous_anchor[0],
                                             candidate_anchor[1] - previous_anchor[1])) <= 0.10))
                if motion_ok:
                    previous_anchor = candidate_anchor
                    xs = [p[0] for p in current.values()]
                    ys = [p[1] for p in current.values()]
                    search_box = [max(0, min(xs) - 0.10), max(0, min(ys) - 0.08),
                                  min(1, max(xs) + 0.10), min(1, max(ys) + 0.08)]
                    search_box = [search_box[0] * width, search_box[1] * height,
                                  search_box[2] * width, search_box[3] * height]
                    lost_frames = 0
                else:
                    current = {}
            if not current:
                current = previous.copy()
                confidence = {name: 0.0 for name in current}
                lost_frames += 1
            # Exponential smoothing makes fast dance motion readable without hiding it.
            for name, xy in current.items():
                if name in previous:
                    current[name] = tuple(smoothing * previous[name][i] + (1 - smoothing) * xy[i] for i in (0, 1))
            previous = current.copy()
            frame = draw_pose(frame, current, confidence, smoothing)
            frame_conf = float(np.mean(list(confidence.values()))) if confidence else 0.0
            cv2.putText(frame, f"pose confidence: {frame_conf:.2f}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(frame)
            rows.append({"frame": frame_no, "time_seconds": frame_no / fps,
                         "overall_confidence": frame_conf,
                         "left_foot_angle_degrees": foot_angle(current, "left"),
                         "right_foot_angle_degrees": foot_angle(current, "right"),
                         "points": {k: {"x": v[0], "y": v[1], "confidence": confidence[k]}
                                    for k, v in current.items()}})
            frame_no += 1
    cap.release()
    writer.release()
    return {"fps": fps, "frames": frame_no, "width": width, "height": height, "data": rows}


def main():
    st.set_page_config(page_title="Dance Pose Tracker", layout="wide")
    st.title("Dance Pose Tracker")
    st.caption("Upload a dance video to detect and track the dancer's major body points.")
    uploaded = st.file_uploader("Choose a video", type=["mp4", "mov", "avi", "mkv"])
    test_video = Path(__file__).parents[2] / "work" / "dance_source.f616.mp4"
    if test_video.exists() and st.button("Load the same test dance video"):
        st.session_state["test_video_bytes"] = test_video.read_bytes()
    col1, col2 = st.columns(2)
    with col1:
        detection = st.slider("Minimum detection confidence", 0.1, 0.9, 0.5, 0.05)
    with col2:
        smoothing = st.slider("Landmark smoothing", 0.0, 0.95, 0.65, 0.05)

    selected_box = None
    video_bytes = uploaded.getvalue() if uploaded else st.session_state.get("test_video_bytes")
    if video_bytes:
        first = cv2.imdecode(np.frombuffer(video_bytes, np.uint8), cv2.IMREAD_COLOR)
        if first is None:
            st.error("Could not read the uploaded video.")
            return
        original_h, original_w = first.shape[:2]
        display_w = min(720, original_w)
        display_h = int(original_h * display_w / original_w)
        first_rgb = cv2.cvtColor(cv2.resize(first, (display_w, display_h)), cv2.COLOR_BGR2RGB)
        st.subheader("Select the dancer to track")
        st.image(Image.fromarray(first_rgb), caption="First frame — use the controls below to frame the dancer")
        st.caption("Coordinates are normalized: 0.0 is the left/top edge and 1.0 is the right/bottom edge.")
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            center_x = st.number_input("Center X", 0.0, 1.0, 0.50, 0.01)
        with b2:
            center_y = st.number_input("Center Y", 0.0, 1.0, 0.50, 0.01)
        with b3:
            box_width = st.number_input("Box width", 0.05, 1.0, 0.30, 0.01)
        with b4:
            box_height = st.number_input("Box height", 0.05, 1.0, 0.70, 0.01)
        selected_box = (max(0.0, center_x - box_width / 2), max(0.0, center_y - box_height / 2),
                       min(1.0, center_x + box_width / 2), min(1.0, center_y + box_height / 2))

    if uploaded and selected_box and st.button("Analyze selected dancer", type="primary"):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / uploaded.name
            out = Path(tmp) / "dance_pose_overlay.mp4"
            src.write_bytes(video_bytes)
            with st.spinner("Tracking the selected dancer frame by frame..."):
                summary = process_video(src, out, detection, smoothing, selected_box)
            st.success(f"Analyzed {summary['frames']} frames at {summary['fps']:.1f} FPS.")
            st.video(out.read_bytes())
            st.download_button("Download annotated video", out.read_bytes(), "dance_pose_overlay.mp4", "video/mp4")
            csv_json = json.dumps(summary, indent=2).encode("utf-8")
            st.download_button("Download landmark coordinates and confidence", csv_json,
                               "dance_pose_landmarks.json", "application/json")
            st.info("Confidence is MediaPipe's per-landmark visibility estimate. If the dancer is fully lost, the tracker holds the last known pose at low confidence rather than switching to another person.")


if __name__ == "__main__":
    main()


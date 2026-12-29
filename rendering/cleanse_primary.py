from __future__ import annotations

import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tracking"))
from app import MODEL_PATH


def cleanse(input_path: Path, output_path: Path):
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    # Same center lock used by the corrected pose tracker. The segmentation
    # mask is generated only in this crop so nearby crowd members are not
    # eligible as the selected person.
    rx0, ry0, rx1, ry1 = 0.34, 0.12, 0.70, 0.98
    x0, y0, x1, y1 = int(rx0 * width), int(ry0 * height), int(rx1 * width), int(ry1 * height)
    crop_w, crop_h = x1 - x0, y1 - y0
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.40,
        min_pose_presence_confidence=0.40,
        min_tracking_confidence=0.40,
        output_segmentation_masks=True,
    )

    with vision.PoseLandmarker.create_from_options(options) as pose:
        frame_no = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            crop = frame[y0:y1, x0:x1]
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            result = pose.detect_for_video(image, int(frame_no * 1000 / fps))

            # Neutral charcoal background makes the dancer silhouette easy to
            # inspect while keeping the original colors on the dancer.
            isolated = np.full_like(frame, (18, 18, 18))
            if result.pose_landmarks and result.segmentation_masks:
                mask = result.segmentation_masks[0].numpy_view().squeeze()
                mask = cv2.resize(mask, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
                # Remove low-confidence fringe pixels, then soften the edge.
                alpha = np.clip((mask - 0.20) / 0.45, 0.0, 1.0)
                alpha = cv2.GaussianBlur(alpha, (0, 0), 2.0)
                alpha3 = alpha[..., None]
                foreground = crop.astype(np.float32)
                background = isolated[y0:y1, x0:x1].astype(np.float32)
                isolated[y0:y1, x0:x1] = np.clip(
                    foreground * alpha3 + background * (1.0 - alpha3), 0, 255
                ).astype(np.uint8)
            writer.write(isolated)
            frame_no += 1

    cap.release()
    writer.release()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: cleanse_primary.py INPUT_VIDEO OUTPUT_VIDEO")
    cleanse(Path(sys.argv[1]), Path(sys.argv[2]))

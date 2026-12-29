from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from refine_late_mask import pose_envelope
import json


def run(source_path: Path, base_path: Path, landmarks_path: Path, output_path: Path):
    src = cv2.VideoCapture(str(source_path)); base = cv2.VideoCapture(str(base_path))
    fps = src.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(src.get(cv2.CAP_PROP_FRAME_WIDTH)), int(src.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    rows = json.loads(landmarks_path.read_text())["data"]
    i = 0
    while True:
        ok1, frame = src.read(); ok2, isolated = base.read()
        if not ok1 or not ok2: break
        t = i / fps
        if 26 <= t <= 33.47:
            guide = pose_envelope(rows[min(i, len(rows)-1)], width, height)
            alpha = cv2.GaussianBlur(guide, (0, 0), 2.0)[..., None]
            bg = np.full_like(frame, (18,18,18), dtype=np.float32)
            isolated = np.clip(frame.astype(np.float32)*alpha + bg*(1-alpha),0,255).astype(np.uint8)
        writer.write(isolated); i += 1
    src.release(); base.release(); writer.release()


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))

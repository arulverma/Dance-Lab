from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np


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
    ("left_heel", "left_toe"), ("right_heel", "right_toe"),
]


def render(landmarks_path: Path, output_path: Path):
    metadata = json.loads(landmarks_path.read_text())
    width, height = metadata["width"], metadata["height"]
    fps = metadata["fps"]
    foot_ys = []
    for row in metadata["data"]:
        for name in ("left_toe", "right_toe", "left_heel", "right_heel", "left_ankle", "right_ankle"):
            point = row.get("points", {}).get(name)
            if point is not None:
                foot_ys.append(float(point["y"]))
    ground_y = min(0.98, max(foot_ys) + 0.03) if foot_ys else 0.85
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    for row in metadata["data"]:
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        gy = int(ground_y * height)
        cv2.line(canvas, (0, gy), (width, gy), (55, 55, 55), 5, cv2.LINE_AA)
        points = row["points"]
        confidence = {name: value["confidence"] for name, value in points.items()}

        for start, end in CONNECTIONS:
            if start not in points or end not in points:
                continue
            p1 = (int(points[start]["x"] * width), int(points[start]["y"] * height))
            p2 = (int(points[end]["x"] * width), int(points[end]["y"] * height))
            strength = min(confidence.get(start, 0), confidence.get(end, 0))
            if strength < 0.18:
                continue
            color = (int(50 * strength), int(210 * strength), int(110 * strength))
            cv2.line(canvas, p1, p2, color, 6, cv2.LINE_AA)

        for name, value in points.items():
            p = (int(value["x"] * width), int(value["y"] * height))
            strength = confidence.get(name, 0)
            if strength < 0.18:
                continue
            color = (int(255 * strength), int(190 * strength), int(50 * strength))
            cv2.circle(canvas, p, 8, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, p, 11, (255, 255, 255), 1, cv2.LINE_AA)

        writer.write(canvas)
    writer.release()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: render_skeleton_only.py LANDMARKS_JSON OUTPUT_VIDEO")
    render(Path(sys.argv[1]), Path(sys.argv[2]))

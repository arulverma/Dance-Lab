from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np


# Hand-guided silhouette keyframes for the selected dancer during the most
# difficult overlap. Points are clockwise around the dancer and are linearly
# interpolated between adjacent keyframes at the source frame rate.
KEYFRAMES = {
    26.0: [(500,710),(590,720),(610,820),(670,850),(760,900),(720,1000),(700,1080),(740,1190),(720,1360),(670,1430),(520,1430),(450,1370),(470,1200),(450,1090),(425,1000),(430,900),(465,840)],
    27.0: [(500,700),(590,720),(605,820),(650,850),(690,950),(690,1080),(690,1180),(710,1350),(650,1430),(500,1420),(450,1360),(455,1180),(435,1090),(445,980),(440,900),(470,820),(480,760)],
    28.0: [(450,710),(560,720),(590,820),(650,850),(700,950),(700,1080),(730,1200),(770,1370),(700,1430),(550,1420),(450,1380),(430,1200),(420,1090),(420,980),(410,900),(430,820),(440,760)],
    29.0: [(520,700),(600,720),(620,820),(680,850),(700,980),(700,1080),(700,1200),(720,1370),(680,1410),(520,1410),(470,1360),(470,1200),(450,1100),(450,980),(470,850),(500,780),(510,740)],
    30.0: [(500,650),(590,660),(620,760),(670,800),(700,900),(720,1000),(700,1120),(720,1350),(680,1420),(500,1410),(450,1360),(460,1200),(440,1050),(420,950),(450,800),(480,720),(490,680)],
    31.0: [(500,650),(590,660),(620,760),(670,800),(700,900),(720,1020),(700,1140),(720,1360),(680,1420),(500,1410),(450,1360),(460,1200),(440,1080),(420,960),(450,800),(480,720),(490,680)],
    32.0: [(500,650),(590,660),(620,760),(680,800),(710,900),(720,1030),(700,1150),(720,1360),(680,1420),(500,1410),(450,1360),(460,1200),(440,1080),(420,960),(450,800),(480,720),(490,680)],
    33.0: [(500,520),(590,520),(620,650),(650,760),(650,900),(700,1050),(680,1160),(700,1360),(660,1420),(500,1420),(450,1360),(460,1200),(440,1080),(420,960),(430,800),(480,650),(490,570)],
}


def polygon_at(t: float) -> np.ndarray:
    keys = sorted(KEYFRAMES)
    if t <= keys[0]:
        pts = KEYFRAMES[keys[0]]
    elif t >= keys[-1]:
        pts = KEYFRAMES[keys[-1]]
    else:
        for a, b in zip(keys, keys[1:]):
            if a <= t <= b:
                f = (t - a) / (b - a)
                pts = [(round((1-f)*pa[0] + f*pb[0]), round((1-f)*pa[1] + f*pb[1]))
                       for pa, pb in zip(KEYFRAMES[a], KEYFRAMES[b])]
                break
    return np.asarray(pts, dtype=np.int32)


def refine(source_path: Path, base_path: Path, output_path: Path):
    src = cv2.VideoCapture(str(source_path)); base = cv2.VideoCapture(str(base_path))
    fps = src.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(src.get(cv2.CAP_PROP_FRAME_WIDTH)), int(src.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    frame_no = 0
    while True:
        ok1, frame = src.read(); ok2, isolated = base.read()
        if not ok1 or not ok2: break
        t = frame_no / fps
        if 26.0 <= t <= 33.47:
            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(mask, [polygon_at(t)], 255)
            # Conservative hand-cleaned exclusions for the two people that
            # overlap the selected dancer at 26–29s. These remove ambiguous
            # crowd regions even if that trims a few outer garment pixels.
            if t <= 29.0:
                mask[700:900, :500] = 0
                mask[1080:1380, :450] = 0
                mask[1080:1380, 730:] = 0
            if t <= 28.5:
                mask[820:1040, 680:] = 0
            mask = cv2.GaussianBlur(mask, (0, 0), 4.0).astype(np.float32)[..., None] / 255.0
            background = np.full_like(frame, (18,18,18), dtype=np.float32)
            isolated = np.clip(frame.astype(np.float32) * mask + background * (1-mask), 0, 255).astype(np.uint8)
        writer.write(isolated); frame_no += 1
    src.release(); base.release(); writer.release()


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: manual_late_cutout.py SOURCE BASE_ISOLATED OUTPUT")
    refine(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))

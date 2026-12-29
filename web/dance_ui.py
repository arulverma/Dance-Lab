from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import mediapipe as mp
import yt_dlp
from imageio_ffmpeg import get_ffmpeg_exe
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


ROOT = Path(__file__).resolve().parents[1]
UI = Path(__file__).resolve().parent / "ui"
PYTHON = ROOT / ".venv" / "bin" / "python"
FFMPEG = get_ffmpeg_exe()
MODEL_PATH = ROOT / "models" / "pose_landmarker_full.task"
SESSIONS_ROOT = Path(tempfile.gettempdir()) / "dance_pose_sessions"
SESSIONS_ROOT.mkdir(parents=True, exist_ok=True)
SESSIONS: dict[str, dict] = {}
LOCK = threading.Lock()


def run(args: list[str]):
    subprocess.run(args, check=True, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def ffmpeg_trim(source: Path, target: Path, start: float, end: float):
    run([FFMPEG, "-y", "-ss", str(start), "-to", str(end), "-i", str(source),
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
         "-c:a", "aac", "-movflags", "+faststart", str(target)])


def add_audio(video: Path, audio_source: Path, target: Path):
    run([FFMPEG, "-y", "-i", str(video), "-i", str(audio_source),
         "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "21", "-c:a", "aac", "-shortest", "-movflags", "+faststart", str(target)])


def cut_count_video(source: Path, target: Path, start: float, end: float):
    run([FFMPEG, "-y", "-ss", str(start), "-to", str(end), "-i", str(source),
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
         "-c:a", "aac", "-movflags", "+faststart", str(target)])


def set_status(session_id: str, **values):
    with LOCK:
        SESSIONS[session_id].update(values)


def number(value, default: float | None = None):
    if value is None or str(value).strip() == "":
        return default
    return float(value)


def clean_url(value: str) -> str:
    value = value.strip()
    markdown = re.match(r"^\[[^]]+\]\((https?://[^)]+)\)$", value)
    if markdown:
        return markdown.group(1)
    return value.strip("<>")


def media_duration(path: Path) -> float | None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    if fps <= 0 or frames <= 0:
        return None
    return float(frames / fps)


def suggest_region(video_path: Path, timestamp: float = 0.0) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open the temporary video for region suggestion.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp) * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError("Could not read a frame for region suggestion.")
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE, num_poses=5,
        min_pose_detection_confidence=0.35, min_pose_presence_confidence=0.35)
    with vision.PoseLandmarker.create_from_options(options) as detector:
        result = detector.detect(image)
    candidates = []
    for pose in result.pose_landmarks or []:
        xs = [float(p.x) for p in pose]
        ys = [float(p.y) for p in pose]
        if not xs or not ys:
            continue
        x0, x1 = max(0.0, min(xs)), min(1.0, max(xs))
        y0, y1 = max(0.0, min(ys)), min(1.0, max(ys))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        area = max(0.0, (x1 - x0) * (y1 - y0))
        confidence = sum(float(getattr(p, "visibility", 0.0) or getattr(p, "presence", 0.0)) for p in pose) / len(pose)
        center_score = max(0.0, 1.0 - ((cx - 0.5) ** 2 + (cy - 0.5) ** 2) ** 0.5 * 2.0)
        score = 0.55 * confidence + 0.25 * center_score + 0.20 * min(1.0, area / 0.22)
        candidates.append((score, x0, y0, x1, y1))
    if not candidates:
        return {"rx0": 0.18, "ry0": 0.05, "rx1": 0.82, "ry1": 1.0, "confidence": 0.0, "fallback": True}
    _, x0, y0, x1, y1 = max(candidates, key=lambda item: item[0])
    pad_x, pad_y = max(0.12, (x1 - x0) * 0.22), max(0.08, (y1 - y0) * 0.12)
    return {"rx0": round(max(0.0, x0 - pad_x), 3), "ry0": round(max(0.0, y0 - pad_y), 3),
            "rx1": round(min(1.0, x1 + pad_x), 3), "ry1": round(min(1.0, y1 + pad_y), 3),
            "confidence": round(max(candidates, key=lambda item: item[0])[0], 3), "fallback": False}


def suggest_from_url(request: dict) -> dict:
    with tempfile.TemporaryDirectory(prefix="dance_suggest_") as temp_dir:
        temp = Path(temp_dir)
        opts = {"format": "bv*[height<=480]/best[height<=480]/best", "outtmpl": str(temp / "source.%(ext)s"),
                "quiet": True, "noplaylist": True, "ffmpeg_location": FFMPEG}
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([clean_url(request["url"])])
        files = sorted(temp.glob("source.*"), key=lambda p: p.stat().st_size, reverse=True)
        if not files:
            raise ValueError("Could not download a frame for region suggestion.")
        return suggest_region(files[0], number(request.get("start"), 0.0))


def analyze(session_id: str, request: dict):
    session = SESSIONS[session_id]
    work = Path(session["work"])
    try:
        set_status(session_id, status="downloading", message="Downloading a temporary copy of the clip…")
        template = str(work / "download.%(ext)s")
        opts = {
            "format": "bv*+ba/b",
            "merge_output_format": "mp4",
            # yt-dlp does not inherit the bundled imageio-ffmpeg executable
            # automatically. Point it at the same binary used by trimming and
            # audio muxing below so separate video/audio streams can merge.
            "ffmpeg_location": FFMPEG,
            "outtmpl": template,
            "quiet": True,
            "noplaylist": True,
        }
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(clean_url(request["url"]), download=True)
        candidates = sorted(work.glob("download.*"), key=lambda p: p.stat().st_size, reverse=True)
        source = next((p for p in candidates if p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}), candidates[0])

        start = number(request.get("start"), 0.0)
        end = number(request.get("end"), info.get("duration") or media_duration(source))
        if end is None:
            raise ValueError("Enter an end time, or use a video with a readable duration.")
        if start < 0 or end <= start:
            raise ValueError("End time must be greater than start time.")
        clip = work / "clip.mp4"
        set_status(session_id, status="preparing", message="Preparing the selected time range…")
        ffmpeg_trim(source, clip, start, end)

        overlay = work / "annotated.mp4"
        landmarks = work / "landmarks.json"
        roi = [number(request.get(k), default) for k, default in (("rx0", .18), ("ry0", .05), ("rx1", .82), ("ry1", 1.0))]
        set_status(session_id, status="tracking", message="Tracking the selected dancer frame by frame…")
        run([str(PYTHON), str(ROOT / "tracking" / "track_reference_fixed.py"), str(clip), str(overlay), str(landmarks),
             "0.40", *[str(x) for x in roi]])
        count_analysis = work / "count_analysis.json"
        run([str(PYTHON), str(ROOT / "analysis" / "build_count_analysis.py"), str(landmarks), str(count_analysis)])

        motion = work / "motion"
        motion.mkdir(exist_ok=True)
        set_status(session_id, status="rendering", message="Rendering the four dance views…")
        run([str(PYTHON), str(ROOT / "rendering" / "render_motion_separation.py"), str(clip), str(landmarks), str(motion)])
        music = work / "music_counts.json"
        bpm = request.get("bpm")
        music_args = [str(PYTHON), str(ROOT / "analysis" / "build_music_counts.py"), str(clip), str(count_analysis), str(music)]
        if bpm:
            music_args.append(str(float(bpm)))
        run(music_args)

        output_names = {
            "lower": "lower_body_only_silent.mp4",
            "upper": "upper_body_only_silent.mp4",
            "full": "full_skeleton_silent.mp4",
            "original": "skeleton_on_original_silent.mp4",
        }
        public = {}
        for key, name in output_names.items():
            silent = motion / name
            final = work / f"{key}.mp4"
            add_audio(silent, clip, final)
            public[key] = f"/media/{session_id}/{final.name}"
        annotated_final = work / "annotated_with_audio.mp4"
        add_audio(overlay, clip, annotated_final)
        public["annotated"] = f"/media/{session_id}/{annotated_final.name}"
        public["source"] = f"/media/{session_id}/{clip.name}"
        public["landmarks"] = f"/media/{session_id}/{landmarks.name}"
        public["analysis"] = f"/media/{session_id}/{music.name}"
        public["count_analysis"] = f"/media/{session_id}/{count_analysis.name}"
        music_data = json.loads(music.read_text())
        count_clips = work / "count_clips"
        count_clips.mkdir(exist_ok=True)
        public["count_clips"] = []
        rendered_original = work / "original.mp4"
        for count_index, item in enumerate(music_data.get("counts", []), 1):
            count_path = count_clips / f"count_{count_index:03d}.mp4"
            cut_count_video(rendered_original, count_path, float(item["start"]), float(item["end"]))
            public["count_clips"].append({
                "index": count_index - 1,
                "section": item.get("section"),
                "count": item.get("count", count_index),
                "start": item.get("start"),
                "end": item.get("end"),
                "url": f"/media/{session_id}/count_clips/{count_path.name}",
            })
        set_status(session_id, status="complete", message="Analysis ready.", outputs=public)
    except Exception as exc:
        set_status(session_id, status="error", message=str(exc))


class Handler(BaseHTTPRequestHandler):
    def _send(self, body: bytes, content_type: str = "text/html; charset=utf-8", status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send((UI / "index.html").read_bytes())
            return
        if parsed.path == "/count-analyzer":
            self._send((UI / "count_analyzer.html").read_bytes())
            return
        if parsed.path.startswith("/api/status/"):
            sid = parsed.path.rsplit("/", 1)[-1]
            data = SESSIONS.get(sid, {"status": "missing", "message": "Session not found."})
            self._send(json.dumps(data).encode(), "application/json")
            return
        if parsed.path.startswith("/media/"):
            bits = parsed.path.split("/")
            if len(bits) >= 4:
                path = SESSIONS_ROOT / bits[2] / "/".join(bits[3:])
                if path.is_file() and path.resolve().is_relative_to(SESSIONS_ROOT.resolve()):
                    self._send(path.read_bytes(), "video/mp4" if path.suffix == ".mp4" else "application/json")
                    return
        self._send(b"Not found", "text/plain; charset=utf-8", 404)

    def do_POST(self):
        if self.path == "/api/suggest":
            length = int(self.headers.get("Content-Length", "0"))
            request = json.loads(self.rfile.read(length))
            if not request.get("url"):
                self._send(json.dumps({"error": "Paste a YouTube or Instagram video URL first."}).encode(), "application/json", 400)
                return
            try:
                self._send(json.dumps(suggest_from_url(request)).encode(), "application/json")
            except Exception as exc:
                self._send(json.dumps({"error": str(exc)}).encode(), "application/json", 500)
            return
        if self.path != "/api/analyze":
            self._send(b"Not found", "text/plain; charset=utf-8", 404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        request = json.loads(self.rfile.read(length))
        if not request.get("url"):
            self._send(json.dumps({"error": "Paste a YouTube or Instagram video URL first."}).encode(), "application/json", 400)
            return
        sid = uuid.uuid4().hex[:12]
        work = SESSIONS_ROOT / sid
        work.mkdir()
        SESSIONS[sid] = {"id": sid, "work": str(work), "status": "queued", "message": "Queued…", "outputs": {}}
        threading.Thread(target=analyze, args=(sid, request), daemon=True).start()
        self._send(json.dumps({"id": sid}).encode(), "application/json", 202)

    def log_message(self, *_):
        return


if __name__ == "__main__":
    port = int(os.environ.get("DANCE_UI_PORT", "8765"))
    print(f"Dance Lab running at http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()

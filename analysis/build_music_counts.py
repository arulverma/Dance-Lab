from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe


def decode_audio(path: Path, sample_rate: int = 22050) -> np.ndarray:
    cmd = [get_ffmpeg_exe(), "-v", "error", "-i", str(path), "-f", "f32le",
           "-ac", "1", "-ar", str(sample_rate), "pipe:1"]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.float32)


def onset_envelope(audio: np.ndarray, sample_rate: int, hop: int = 256, window: int = 1024):
    if len(audio) < window:
        audio = np.pad(audio, (0, window - len(audio)))
    frame_count = 1 + (len(audio) - window) // hop
    shape = (frame_count, window)
    strides = (audio.strides[0] * hop, audio.strides[0])
    frames = np.lib.stride_tricks.as_strided(audio, shape=shape, strides=strides).copy()
    frames *= np.hanning(window)
    spectrum = np.abs(np.fft.rfft(frames, axis=1))
    flux = np.maximum(np.diff(spectrum, axis=0), 0.0).sum(axis=1)
    flux = np.r_[flux[0], flux]
    flux -= np.median(flux)
    scale = np.percentile(flux, 95) or 1.0
    return np.clip(flux / scale, 0, None), sample_rate / hop


def _phase_score(onset: np.ndarray, beat_lag: int) -> float:
    """Measure how much onset energy lands on a candidate beat grid."""
    if beat_lag < 1:
        return 0.0
    best = 0.0
    # A small phase search prevents the score from depending on the arbitrary
    # first audio frame. The grid is intentionally coarse; phase is refined
    # separately by align_phase() after the tempo is selected.
    for offset in range(0, beat_lag, max(1, beat_lag // 12)):
        indices = np.arange(offset, len(onset), beat_lag)
        if len(indices):
            best = max(best, float(onset[indices].mean()))
    return best


def tempo_candidates(onset: np.ndarray, frame_rate: float) -> list[dict]:
    """Return ranked raw tempo candidates without octave normalization.

    Dance music often has strong half-time/double-time periodicities. The old
    implementation silently forced every result into 90-170 BPM, which could
    convert a genuine ~82 BPM candidate into a false ~164 BPM lock. Keeping
    the raw candidates lets the caller require metadata or user confirmation
    when the signal is ambiguous.
    """
    centered = onset - onset.mean()
    ac = np.correlate(centered, centered, mode="full")[len(centered) - 1:]
    min_lag = max(1, int(frame_rate * 60 / 180))
    max_lag = min(len(ac) - 1, int(frame_rate * 60 / 60))
    if max_lag <= min_lag:
        lag = min_lag
        return [{"bpm": 60.0 * frame_rate / lag, "lag": lag,
                 "autocorrelation_score": 0.0, "phase_score": 0.0,
                 "combined_score": 0.0}]

    search = ac[min_lag:max_lag + 1]
    local_peaks = []
    for index in range(1, len(search) - 1):
        if search[index] >= search[index - 1] and search[index] >= search[index + 1]:
            local_peaks.append(min_lag + index)
    if not local_peaks:
        local_peaks = [min_lag + int(np.argmax(search))]

    # Keep the strongest raw periodicities, then add nearby rounded lags only
    # when they are genuinely distinct. No 2x/0.5x conversion is applied.
    local_peaks.sort(key=lambda lag: float(ac[lag]), reverse=True)
    selected = []
    for lag in local_peaks:
        bpm = 60.0 * frame_rate / lag
        if all(abs(bpm - item["bpm"]) > 1.5 for item in selected):
            selected.append({"bpm": bpm, "lag": lag})
        if len(selected) >= 10:
            break

    ac_scale = max(float(ac[min_lag:max_lag + 1].max()), 1e-9)
    phase_values = [_phase_score(onset, item["lag"]) for item in selected]
    phase_scale = max(phase_values) if phase_values else 1.0
    for item, phase_value in zip(selected, phase_values):
        ac_score = max(0.0, float(ac[item["lag"]]) / ac_scale)
        phase_score = phase_value / phase_scale if phase_scale else 0.0
        item["autocorrelation_score"] = ac_score
        item["phase_score"] = phase_score
        item["combined_score"] = 0.65 * ac_score + 0.35 * phase_score
    selected.sort(key=lambda item: item["combined_score"], reverse=True)
    return selected


def estimate_bpm(onset: np.ndarray, frame_rate: float) -> tuple[float, int, list[dict]]:
    candidates = tempo_candidates(onset, frame_rate)
    best = candidates[0]
    return best["bpm"], best["lag"], candidates


def align_phase(onset: np.ndarray, frame_rate: float, beat_lag: int) -> int:
    best_offset, best_score = 0, -1.0
    # Search phase at 10 ms resolution. The winning phase maximizes onset
    # energy on the resulting beat grid.
    step = max(1, int(round(frame_rate * 0.01)))
    for offset in range(0, beat_lag, step):
        indices = np.arange(offset, len(onset), beat_lag)
        score = float(onset[indices].sum())
        if score > best_score:
            best_offset, best_score = offset, score
    return best_offset


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else 0.0


def build(audio_path: Path, features_path: Path, output_path: Path,
          bpm_override: float | None = None, metadata_path: Path | None = None):
    source = json.loads(features_path.read_text())
    metadata = json.loads(metadata_path.read_text()) if metadata_path else {}
    audio = decode_audio(audio_path)
    onset, frame_rate = onset_envelope(audio, 22050)
    auto_bpm, auto_lag, tempo_options = estimate_bpm(onset, frame_rate)
    metadata_bpm = metadata.get("bpm")
    metadata_bpm = float(metadata_bpm) if metadata_bpm is not None else None
    if bpm_override is not None:
        bpm = float(bpm_override)
        bpm_source = "user_override"
    elif metadata_bpm is not None:
        bpm = metadata_bpm
        bpm_source = "track_metadata"
    else:
        bpm = auto_bpm
        bpm_source = "audio_autocorrelation"
    beat_lag = max(1, int(round(frame_rate * 60 / bpm))) if bpm_source != "audio_autocorrelation" else auto_lag
    phase = align_phase(onset, frame_rate, beat_lag)
    duration = float(source["duration_seconds"])
    beat_interval = 60.0 / bpm
    first_beat = phase / frame_rate
    beat_times = []
    t = first_beat
    while t < duration + beat_interval:
        if t >= -0.05:
            beat_times.append(max(0.0, t))
        t += beat_interval

    counts = []
    for i, start in enumerate(beat_times[:-1]):
        end = min(duration, beat_times[i + 1])
        if end <= start:
            continue
        section = i // 8 + 1
        count_in_section = i % 8 + 1
        chunk = [x for x in source["features"] if start <= x["time"] < end]
        left_angles = [x.get("left_foot_angle") for x in chunk if x.get("left_foot_angle") is not None]
        right_angles = [x.get("right_foot_angle") for x in chunk if x.get("right_foot_angle") is not None]
        left_angle_change = abs(left_angles[-1] - left_angles[0]) if len(left_angles) > 1 else 0.0
        right_angle_change = abs(right_angles[-1] - right_angles[0]) if len(right_angles) > 1 else 0.0
        left_states = sorted(set(x.get("left_foot_state", "unknown") for x in chunk))
        right_states = sorted(set(x.get("right_foot_state", "unknown") for x in chunk))
        lean = mean([x.get("torso_lean_degrees") for x in chunk])
        bend = mean([x.get("spine_bend_proxy_degrees") for x in chunk])
        labels = []
        if "airborne" in left_states or "airborne" in right_states:
            labels.append("airborne foot")
        elif "sliding" in left_states or "sliding" in right_states:
            labels.append("step / slide")
        elif left_states == ["planted"] and right_states == ["planted"]:
            labels.append("plant / hold")
        if max(left_angle_change, right_angle_change) > 18:
            labels.append("foot rotation / pivot")
        if abs(lean) > 10:
            labels.append("torso lean")
        if bend > 12:
            labels.append("spine bend / arch proxy")
        counts.append({
            "count": count_in_section,
            "section": section,
            "beat_index": i + 1,
            "start": round(start, 4),
            "end": round(end, 4),
            "labels": labels,
            "confidence": round(mean([x.get("confidence") for x in chunk]), 3),
            "left_foot_states": sorted(set(x.get("left_foot_state", "unknown") for x in chunk)),
            "right_foot_states": sorted(set(x.get("right_foot_state", "unknown") for x in chunk)),
            "left_foot_angle_change": round(left_angle_change, 2),
            "right_foot_angle_change": round(right_angle_change, 2),
            "mean_torso_lean_degrees": round(lean, 2),
            "mean_spine_bend_proxy_degrees": round(bend, 2),
            "mean_torso_twist_proxy_degrees": round(mean([x.get("torso_twist_proxy_degrees") for x in chunk]), 2),
        })
    sections = []
    for section_number in sorted(set(x["section"] for x in counts)):
        items = [x for x in counts if x["section"] == section_number]
        sections.append({"section": section_number, "start": items[0]["start"],
                         "end": items[-1]["end"], "counts": [x["count"] for x in items]})
    top_score = tempo_options[0]["combined_score"] if tempo_options else 0.0
    second_score = tempo_options[1]["combined_score"] if len(tempo_options) > 1 else 0.0
    score_margin = top_score - second_score
    # A narrow margin means the audio contains competing periodicities (often
    # half-time/double-time). It is still useful as a provisional estimate,
    # but it must not be presented as verified tempo.
    tempo_status = ("user_override" if bpm_override is not None else "verified_metadata") if bpm_source != "audio_autocorrelation" else ("estimated" if score_margin >= 0.12 else "ambiguous")
    output_path.write_text(json.dumps({
        "source_audio": audio_path.name,
        "fps": source["fps"],
        "duration_seconds": duration,
        "bpm": round(bpm, 3),
        "auto_bpm": round(auto_bpm, 3),
        "bpm_source": bpm_source,
        "track_metadata": metadata or None,
        "tempo_status": tempo_status,
        "tempo_confidence": round(max(0.0, min(1.0, score_margin / 0.3)), 3),
        "tempo_candidates": [{
            "bpm": round(item["bpm"], 3),
            "autocorrelation_score": round(item["autocorrelation_score"], 4),
            "phase_score": round(item["phase_score"], 4),
            "combined_score": round(item["combined_score"], 4),
        } for item in tempo_options],
        "beat_interval_seconds": round(beat_interval, 5),
        "first_beat_seconds": round(first_beat, 5),
        "beat_detection": "spectral-flux onset envelope with autocorrelation BPM and phase alignment",
        "count_grid_is_music_aligned": True,
        "beats": [round(x, 4) for x in beat_times if x <= duration],
        "eight_count_sections": sections,
        "counts": counts,
        "features": source["features"],
    }, indent=2))


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5, 6):
        raise SystemExit("usage: build_music_counts.py AUDIO FEATURES_JSON OUTPUT_JSON [BPM_OVERRIDE] [METADATA_JSON]")
    override = float(sys.argv[4]) if len(sys.argv) >= 5 else None
    metadata_path = Path(sys.argv[5]) if len(sys.argv) == 6 else None
    build(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), override, metadata_path)

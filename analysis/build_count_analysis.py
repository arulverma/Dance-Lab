from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def p(row, name):
    v = row["points"].get(name)
    return (v["x"], v["y"]) if v else None


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1]) if a and b else 0.0


def avg(values):
    values = [x for x in values if x is not None]
    return sum(values) / len(values) if values else 0.0


def angle(a, b):
    if not a or not b:
        return 0.0
    return math.degrees(math.atan2(a[1], a[0]) - math.atan2(b[1], b[0]))


def normalize_angle(value):
    while value > 180:
        value -= 360
    while value < -180:
        value += 360
    return value


def build(src: Path, out: Path):
    meta = json.loads(src.read_text())
    rows, fps = meta["data"], float(meta["fps"])
    features, old = [], None
    foot_y_values = [v[1] for row in rows for name in ("left_ankle", "left_heel", "left_toe", "right_ankle", "right_heel", "right_toe")
                     if (v := p(row, name))]
    floor_y = sorted(foot_y_values)[int(0.90 * (len(foot_y_values) - 1))] if foot_y_values else 0.94
    floor_y = max(0.75, min(0.98, floor_y))
    for row in rows:
        item = {"frame": row["frame"], "time": row["time_seconds"],
                "confidence": row.get("overall_confidence", 0.0),
                "left_foot_angle": row.get("left_foot_angle_degrees"),
                "right_foot_angle": row.get("right_foot_angle_degrees")}
        for side in ("left", "right"):
            pts = {part: p(row, f"{side}_{part}") for part in ("ankle", "heel", "toe")}
            speed = avg([dist(pts[k], old.get(f"{side}_{k}") if old else None) for k in pts]) * fps
            height = avg([v[1] for v in pts.values() if v])
            item[f"{side}_foot_speed"] = round(speed, 5)
            item[f"{side}_foot_height"] = round(height, 5)
            point_conf = avg([row["points"].get(f"{side}_{part}", {}).get("confidence") for part in ("ankle", "heel", "toe")])
            floor_distance = floor_y - height
            if point_conf < 0.35:
                state = "unknown"
            elif floor_distance > 0.10:
                state = "airborne"
            elif abs(floor_distance) <= 0.06 and speed < 0.22:
                state = "planted"
            elif abs(floor_distance) <= 0.08 and speed >= 0.22:
                state = "sliding"
            else:
                state = "transition"
            item[f"{side}_foot_contact_score"] = round(max(0.0, min(1.0, 1.0 - abs(floor_distance) / 0.12)) * point_conf, 3)
            item[f"{side}_foot_state"] = state
        wrists = ["left_wrist", "right_wrist", "left_elbow", "right_elbow"]
        item["upper_motion"] = round(avg([dist(p(row, n), old.get(n) if old else None) for n in wrists]) * fps, 5)
        shoulders = [x for x in (p(row, "left_shoulder"), p(row, "right_shoulder")) if x]
        hips = [x for x in (p(row, "left_hip"), p(row, "right_hip")) if x]
        if not shoulders or not hips:
            shoulders = shoulders or [(0.5, 0.4)]
            hips = hips or [(0.5, 0.6)]
        sm, hm = (avg([x[0] for x in shoulders]), avg([x[1] for x in shoulders])), (avg([x[0] for x in hips]), avg([x[1] for x in hips]))
        head = p(row, "head") or (sm[0], sm[1] - 0.1)
        pelvis_to_rib = (sm[0] - hm[0], sm[1] - hm[1])
        rib_to_neck = (head[0] - sm[0], head[1] - sm[1])
        shoulder_axis = (shoulders[-1][0] - shoulders[0][0], shoulders[-1][1] - shoulders[0][1])
        hip_axis = (hips[-1][0] - hips[0][0], hips[-1][1] - hips[0][1])
        item["torso_lean_degrees"] = round(math.degrees(math.atan2(sm[0] - hm[0], hm[1] - sm[1])), 2)
        item["torso_length"] = round(dist(sm, hm), 5)
        item["spine_bend_proxy_degrees"] = round(abs(normalize_angle(angle(pelvis_to_rib, rib_to_neck))), 2)
        item["torso_twist_proxy_degrees"] = round(normalize_angle(angle(shoulder_axis, hip_axis)), 2)
        item["torso_points"] = {"pelvis": hm, "lumbar": ((hm[0] + sm[0]) / 2, (hm[1] + sm[1]) / 2),
                                "ribcage": sm, "neck": head}
        features.append(item)
        old = {n: p(row, n) for n in set(wrists + [f"{s}_{part}" for s in ("left", "right") for part in ("ankle", "heel", "toe")])}

    duration = (len(rows) - 1) / fps
    counts, step, start, number = [], 0.5, 0.0, 1
    while start < duration:
        end = min(duration, start + step)
        chunk = [x for x in features if start <= x["time"] < end or (end >= duration and x["time"] <= end)]
        if not chunk:
            break
        ls, rs = avg([x["left_foot_speed"] for x in chunk]), avg([x["right_foot_speed"] for x in chunk])
        la = abs((chunk[-1]["left_foot_angle"] or 0) - (chunk[0]["left_foot_angle"] or 0))
        ra = abs((chunk[-1]["right_foot_angle"] or 0) - (chunk[0]["right_foot_angle"] or 0))
        labels = []
        if max(ls, rs) > 0.75: labels.append("step / weight transfer")
        if max(la, ra) > 18: labels.append("foot rotation / pivot")
        if not labels and max(ls, rs) < 0.22: labels.append("plant / hold")
        if not labels: labels.append("foot transition")
        if avg([x["upper_motion"] for x in chunk]) > 0.7: labels.append("upper-body motion")
        if any(x["left_foot_state"] == "airborne" or x["right_foot_state"] == "airborne" for x in chunk): labels.append("airborne foot")
        if avg([abs(x["torso_lean_degrees"]) for x in chunk]) > 10: labels.append("torso lean")
        if avg([x["spine_bend_proxy_degrees"] for x in chunk]) > 12: labels.append("spine bend / arch proxy")
        counts.append({"count": number, "start": round(start, 4), "end": round(end, 4), "labels": labels,
                       "confidence": round(avg([x["confidence"] for x in chunk]), 3),
                       "left_foot_speed": round(ls, 4), "right_foot_speed": round(rs, 4),
                       "left_foot_angle_change": round(la, 2), "right_foot_angle_change": round(ra, 2),
                       "left_foot_states": sorted(set(x["left_foot_state"] for x in chunk)),
                       "right_foot_states": sorted(set(x["right_foot_state"] for x in chunk)),
                       "mean_torso_lean_degrees": round(avg([x["torso_lean_degrees"] for x in chunk]), 2),
                       "mean_spine_bend_proxy_degrees": round(avg([x["spine_bend_proxy_degrees"] for x in chunk]), 2),
                       "mean_torso_twist_proxy_degrees": round(avg([x["torso_twist_proxy_degrees"] for x in chunk]), 2)})
        start, number = end, number + 1
    out.write_text(json.dumps({"fps": fps, "duration_seconds": duration, "floor_y_normalized": floor_y, "default_bpm": 120,
                               "count_grid_is_editable": True, "features": features, "counts": counts}, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 3: raise SystemExit("usage: build_count_analysis.py LANDMARKS_JSON OUTPUT_JSON")
    build(Path(sys.argv[1]), Path(sys.argv[2]))

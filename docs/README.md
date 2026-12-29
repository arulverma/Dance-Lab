# Dance Pose Tracker MVP

This prototype accepts a video upload and asks the user to draw a box around the dancer to track on the first frame. MediaPipe Pose then runs only inside a moving search region around that selected dancer, so nearby people are not considered as alternate targets. The app overlays the requested points and connections and exports frame-by-frame normalized coordinates, confidence values, and foot angles.

For the no-frontend workflow, use `track_reference_fixed.py` with a reference image of the dancer. It uses the reference to establish the identity, then analyzes a fixed region around that dancer so the pose model cannot hand off to another person.

```bash
.venv/bin/python track_reference_fixed.py VIDEO OUTPUT_VIDEO OUTPUT_JSON
```

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app currently tracks one selected person. `waist` is estimated from the midpoint of the hips, `head` from the nose and ears, and each foot uses ankle, heel, and toe landmarks. Confidence is a visibility estimate, not a calibrated probability.

## Next engineering steps

- Add a re-selection control for cases where the dancer leaves the search region for an extended period.
- Replace the simple exponential smoothing with a temporal filter that handles occlusion and fast motion.
- Calibrate confidence on a labeled dance dataset and distinguish detection confidence from tracking confidence.
- Add a time-series feature layer for joint angles, velocity, rhythm, and comparison to a reference performance.

## Music tempo and count grid

`build_music_counts.py` now keeps the raw tempo candidates instead of forcing
every audio estimate into a conventional dance range. This matters because a
track can have equally strong half-time and double-time pulses. When the
candidate margin is small, the output is marked `tempo_status: "ambiguous"`
rather than presenting the result as verified.

```bash
outputs/dance_pose_tracker/.venv/bin/python outputs/dance_pose_tracker/build_music_counts.py \
  AUDIO FEATURES_JSON OUTPUT_JSON [BPM_OVERRIDE] [METADATA_JSON]
```

The optional metadata JSON can contain a trusted `bpm` plus identification
fields such as `title`, `artist`, `isrc`, and `source`. Explicit BPM override
takes priority, then metadata BPM, then the audio estimate. A Shazam-like
recognizer should supply the track identity/ISRC; a trusted tempo metadata
lookup or user confirmation should supply BPM because recognition services do
not consistently return BPM as part of their standard result.

## Future public-access plan

Keep the current local processor as the development workflow for now. When we
want to share it with others, the first low-cost option is a temporary
Cloudflare Quick Tunnel in front of the local server:

```bash
cloudflared tunnel --url http://localhost:8765
```

That gives the running local app a temporary HTTPS URL while the host machine
stays online. Before sharing it broadly, add access control, request limits,
automatic temporary-file cleanup, and a privacy/retention notice.

GitHub Pages can later host a static landing page or frontend, but the Python,
FFmpeg, MediaPipe, and yt-dlp processing must remain on a separate backend.

# Project structure

## Runtime flow

1. `web/dance_ui.py` accepts a source video, time range, and optional target region.
2. `tracking/track_reference_fixed.py` follows the selected dancer and writes landmarks.
3. `analysis/build_count_analysis.py` and `analysis/build_music_counts.py` derive movement and count data.
4. `rendering/render_motion_separation.py` creates the full, lower-body, upper-body, and original-video views.
5. The browser UI in `web/ui/` presents the temporary session outputs.

## Where to make changes

- Tracking behavior: `tracking/`
- Count or BPM logic: `analysis/`
- Video composition and drawing: `rendering/`
- HTTP endpoints or page layout: `web/`
- Explanatory notes and plans: `docs/`

The old `web/legacy/count_analyzer.html` is retained only as a reference. The active count analyzer is `web/ui/count_analyzer.html`.

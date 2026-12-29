# Dance Pose Tracker

The project documentation lives in [`docs/README.md`](docs/README.md).

## Source layout

- `tracking/` — pose detection, selected-dancer tracking, and shared landmark definitions
- `analysis/` — count and music analysis
- `rendering/` — skeleton and motion-view renderers
- `web/` — local web server and browser UI
- `models/` — MediaPipe model assets
- `docs/` — project notes and implementation plans

Generated videos and analysis data remain at the project root for compatibility with the existing work. New temporary sessions are written outside the project directory.

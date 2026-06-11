# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project does

`dayz-minimap` detects the **player position marker** on DayZ minimap screenshots. The
player marker is a small **solid cyan disc with a lighter directional arrow inside it**.
The detector must distinguish it from look-alike decoys:

- **Waypoints** — hollow cyan rings, usually with a tail/leader-line (the dominant decoy).
- **POI symbols** — white diamond-with-bar landmark icons (not cyan).
- **Place labels** — white Cyrillic text (not cyan).

The marker's pixel size scales with image resolution (~3.1% of the shorter image side, i.e.
`MARKER_RATIO = 0.031`), so candidate sizing is derived from image dimensions, never hard-coded.

## Commands

```bash
uv sync                          # install deps + dev group into .venv
uv run pytest                    # run all tests
uv run pytest tests/test_detector.py::test_locates_lone_player_disc   # single test
uv run python tools/make_overlay.py <image.png> <out_dir>             # render labeling overlay
uv run python tools/verify_labels.py <out.png> [max_n]               # montage of existing labels
uv run python tools/review_server.py                                 # HITL review web app -> http://127.0.0.1:9000
```

## Architecture

**Detection pipeline** (`src/dayz_minimap/detector.py`) — the runtime, automatic detector:
1. `find_candidates` — HSV cyan threshold (`CYAN_LOWER/UPPER`), then
   `connectedComponentsWithStats`. Components are filtered by area and bbox size derived from
   `expected_marker_px`. Each survivor becomes a `Candidate` carrying `fill` (area / bbox area:
   high = solid disc, low = hollow ring) and mean `saturation`.
2. `player_score` — rewards high fill, high saturation, and size-fit (Gaussian around expected
   px). This is what separates the solid player disc from hollow-ring waypoints.
3. `detect_player` — picks the highest-scoring candidate; **abstains** (returns `None`) if
   confidence < `CONFIDENCE_MIN`. Returns a `Detection`.

The tuned constants (`CYAN_LOWER/UPPER`, `MARKER_RATIO`, `CONFIDENCE_MIN`) are the heart of the
detector — they were measured from real markers and are synthetic-calibrated. Changing thresholds
is the main lever; recalibrate against `sources/` before trusting confidence numbers.

**Testing** (`tests/`) — pytest, functional style. `synthetic.py` (imported directly as
`from synthetic import ...`) generates synthetic minimaps with **known ground truth** at the real
~12-16px marker scale: `draw_player` (solid disc + arrow), `draw_waypoint` (hollow ring + tail
decoy), `draw_poi`, `draw_text`. Tests assert the detector locates the player, prefers the disc
over ring decoys, and abstains on blank/waypoint-only maps. Keep synthetic geometry faithful to
the real markers — it is the contract the detector is calibrated against.

**Golden labeling pipeline** (separate from the detector) — builds a human/vision-verified dataset:
- `sources/` holds ~1286 real minimap PNGs; each labeled image gets a `<stem>.json` sidecar with
  `player: {present, x, y, angle_deg, confidence}`, `source` (`vision`/`manual_estimate`/`absent`),
  and `needs_review`. Sidecar writing is **idempotent** — existing `.json` files are skipped.
- `tools/make_overlay.py` uses a **generous** cyan filter (wider than the detector's) for high
  recall, masks the bottom-right HUD watermark, and renders a numbered overlay + zoom strip so a
  vision agent can pick the player by candidate index. Candidates are sorted solid-first.
- `tools/label_workflow.js` is a Claude Code **Workflow** script (run via the Workflow tool, not
  node) that fans out vision agents in batches over `sources/` to write the sidecars.
- `tools/verify_labels.py` tiles labeled markers into a montage for at-a-glance human verification.
- `tools/zoom_crop.py` — quick nearest-neighbor zoom of an image region for manual inspection.
- `tools/rotate_augment.py` — data augmentation: rotates a labeled PNG by 90/180/270 **clockwise**
  and writes `<rot>-<stem>.png/.json` with recalculated `x/y/angle_deg` (bearing just gains `rot`)
  plus `source_image`/`rotation_deg` meta fields. Default output `sources_rotated/`.
- `training_set/` is the live dataset the model trains on: the originals **plus** their three
  rotated copies side by side. Rotated copies are derived data — regenerate them from the original
  rather than editing them directly.

**HITL review web app** (`tools/review_server.py` + `tools/review_ui.html`) — a local
human-in-the-loop tool to verify/correct labels, pointed at **`training_set/`**. FastAPI backend
(dev-only deps) + a single vanilla-JS page (no npm). Three columns: (1) queue sorted by
**uncertainty** — detector abstentions first, then ascending confidence; only originals are queue
items, the `<rot>-` rotated copies are excluded; (2) the minimap with the marker overlay — click
the hero's center, drag outward to set facing — plus a **linked strip** of the image's rotated
copies, each drawn with its own sidecar marker and an amber `stale` badge when a rotated label no
longer matches the transform of the original's label; (3) approve / drop / postpone. All ranking
and sidecar-write logic lives in `tools/review_core.py` (framework-free, unit-tested in
`tests/test_review_core.py`). Detector results are cached to `tools/review_cache.json` (first
queue load runs `detect_player` over all originals, then instant; gitignored). Approving writes
a `source="human"` sidecar; only those count as reviewed (existing `vision`/`manual_estimate`
sidecars are pre-filled suggestions). Approving does **not** rewrite the rotated copies' sidecars —
the stale badge is what surfaces the drift. Dropping **moves** the PNG to `training_set/dropped/`
(non-destructive) and records `present=false`. Postponing **moves** the PNG + sidecar to
`sources_postponed/` at the repo root (the directory is the postpone state — there is no state
file); approving or dropping a postponed image moves it back first.
`tests/` are importable across `tools/` via the root `conftest.py`.

Note the two cyan filters differ on purpose: the detector's is **tight** (precision, to avoid false
positives at runtime); the overlay tool's is **generous** (recall, so the true disc is always among
candidates for a human/agent to choose). Don't unify them.

## Conventions

- Python ≥3.12, `uv` for all dependency/run management. Keep the package **framework-agnostic** —
  only `numpy` + `opencv-python` as runtime deps; do not add heavy frameworks.
- OpenCV images are BGR `np.uint8` arrays; HSV thresholds use OpenCV's hue range (0-180).
- Image angle convention in code: 0 = +x (right), increasing clockwise (y points down). Label
  sidecar `angle_deg` uses **compass bearing**: 0 = up/North, clockwise. Mind the difference.

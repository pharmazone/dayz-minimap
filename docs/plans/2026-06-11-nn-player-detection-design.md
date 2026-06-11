# NN-based player position + angle detection — design

2026-06-11

## Goal

Train and compare two neural-network approaches that detect the player marker on DayZ
minimap screenshots: position `(x, y)` in pixels, facing angle (compass bearing), and
presence (the model must abstain when no player marker is on the map). The better model
becomes a second detector alongside the classical one in `src/dayz_minimap/detector.py`.

## Dataset

- `dataset/` — 5,094 human-verified PNG+JSON pairs (~467×467 px), 5,004 with the player
  present, 90 absent (negatives). Sidecar: `player: {present, x, y, angle_deg, confidence}`,
  all `source="human"`.
- Files come from ~320 recording sessions (UUID filename prefixes). Each session has
  ~12 near-identical frames plus 90/180/270° rotated copies (`<rot>-<uuid>_<n>.png`).
- **Split rule:** group by session UUID (rotation prefix stripped) so a session and all of
  its rotated copies land entirely in train or entirely in val. ~85/15 split, fixed seed.
- `angle_deg` is a compass bearing (0 = North/up, clockwise). Train on `sin/cos` of the
  bearing; never regress raw degrees (wraparound breaks MSE).

## Approach 1 — heatmap CNN (expected winner)

- Input resized to 448×448. Small fully-convolutional encoder-decoder (~1–2 M params).
- Output: 112×112 heatmap supervised with a Gaussian (σ ≈ marker radius at output scale)
  centered on the label; loss MSE (or focal if needed). Two extra output channels carry
  sin/cos, supervised only inside the Gaussian footprint.
- Inference: peak of the heatmap → position (with sub-pixel refinement), sin/cos read at
  the peak → bearing, peak value < threshold → abstain (presence).
- Rationale: local appearance learning is robust to waypoint-ring decoys; fully
  convolutional so resolution-flexible.

## Approach 2 — direct regression CNN (baseline)

- Same 448×448 input. Compact conv backbone → global average pool → three heads:
  `(x, y)` normalized to [0, 1], `(sin, cos)`, presence logit.
- Losses: smooth-L1 (position, masked when absent) + cosine/MSE on the unit vector
  (masked when absent) + BCE (presence).
- Rationale: simplest possible NN baseline; known weakness on tiny targets and decoys —
  that is exactly what the comparison should show.

## Code layout

```
training/            # dev-only, never imported by src/dayz_minimap at runtime
  dataset.py         # sidecar loading, session-grouped split, bearing→sin/cos, transforms
  model_heatmap.py
  model_regression.py
  train.py           # shared loop, MPS/CUDA/CPU autodetect, checkpoints to training/runs/
  evaluate.py        # side-by-side metrics table on the shared val split
  export_onnx.py     # winner → models/player_detector.onnx
```

- PyTorch goes into a `training` dependency group (`uv add --group training torch ...`).
  Runtime package stays numpy + opencv only.
- Deployment: export the winning model to ONNX, run via `cv2.dnn` in a new
  `detect_player_nn()` wrapper returning the same `Detection` dataclass (abstains → `None`).

## Evaluation (shared val split)

- Position: median and p95 error in px (at original image scale).
- Angle: median absolute bearing error in degrees (circular difference).
- Presence: precision/recall using the 90 absent images and abstention threshold.
- Initial success bar (subject to change later): position error ≤ marker radius (~7 px),
  angle error ≤ 15°, on the grouped val split. The bar is a starting point, not a contract.

## Later phases (deferred, not rejected)

To try after the two-way comparison lands:

1. Heavy detection frameworks (YOLO/ultralytics/mmdet) as a third contender against the
   in-house models.
2. Replacement of the classical detector with the NN once it proves out on real usage.
3. Hyperparameter search beyond what is needed for the initial fair comparison.

# dayz-minimap

Detects the **player marker** on DayZ minimap screenshots: position `(x, y)`, **facing
angle**, and a confidence — or abstains when no player is on the map. The marker is a small
(~3% of the image side) solid cyan disc with a directional arrow, surrounded by look-alike
decoys: hollow cyan waypoint rings, cyan trails/shorelines, white POI icons.

The shipped detector is a **1.1M-parameter fully-convolutional heatmap CNN** (CenterNet-style
penalty-reduced focal loss, sin/cos angle channels, calibrated presence threshold), exported
to ONNX and running on plain **numpy + OpenCV** (`cv2.dnn`) in ~50 ms per image on CPU —
no PyTorch at inference time.

## Results

Measured with the deployed model (`training/runs/heatmap_focal40`) on the session-grouped
validation split (~750 images never trained on) and on the generated test sets described in
[Datasets](#datasets):

| dataset | n | median position err | p95 position err | median angle err | precision / recall |
|---|---|---|---|---|---|
| validation split | 752 | **1.46 px** | 3.36 px | **3.07°** | 0.995 / 1.000 |
| `dataset_unseen` (fixed 45°) | 33 | 1.66 px | 3.56 px | 3.22° | 1.000 / 1.000 |
| `dataset_unseen_random`, val-origin | 166 | 1.54 px | 3.32 px | 3.45° | 1.000 / 1.000 |
| `dataset_unseen_random`, train-origin | 963 | 1.52 px | 3.42 px | 3.16° | 1.000 / 1.000 |

Val-origin and train-origin scores on the random-rotation set are statistically identical —
the model is genuinely rotation-invariant rather than leaning on memorized map content.

`dataset_hard_negatives` (323 player-absent images, all containing cyan decoys) is the
adversarial stress test: the images were *selected* because they provoke a response from
this model, so its numbers describe worst-case decoy pressure, not expected accuracy:

| metric | value |
|---|---|
| false-positive rate at the deployed threshold (0.048) | 66.9% (216/323) |
| median / max peak confidence on decoys | 0.26 / 0.91 |

For comparison, on the 12 *unmined* val-split absent images the model false-fires on one
ambiguous scene (a solid cyan disc the labeler judged to be a waypoint) and its three
rotated copies — see the precision column above. The hard-negative set exists as extra
training material (`--extra-data`), not as a benchmark.

### Error distributions

![position error histogram](docs/img/hist_position_error.png)

![angle error histogram](docs/img/hist_angle_error.png)

The angle tail is worth knowing about: ~4% of images exceed 15°, including rare near-180°
flips when the marker's directional arrow is barely resolvable at low resolutions. Position
is unaffected in those cases.

### Examples

Picked by validation position error (best / median / worst). Each panel shows the minimap
with the detection boxed, a zoomed crop of the marker, and predicted-vs-label numbers
(position, angle, confidence).

**Best**

![best](results/dataset/270-795d7d34-2357-4c1e-ab1d-41dcde053529_2481_result.png)

**Second best**

![best2](results/dataset/f497db90-42b3-4540-bb82-48322fc14d4c_1149_result.png)

**Median**

![median](results/dataset/180-f497db90-42b3-4540-bb82-48322fc14d4c_855_result.png)

**Median**

![median2](results/dataset/49f04baa-83a1-4f0c-ab05-7cd6e9ad2a30_1229_result.png)

**Second worst**

![worst2](results/dataset/270-49f04baa-83a1-4f0c-ab05-7cd6e9ad2a30_1138_result.png)

**Worst**

![worst](results/dataset/2003_result.png)

The worst case (19.5 px, conf 0.42) is the residual failure mode: a cyan trail/route stripe
mistaken for the marker — under 1% of validation images.

## Using the ONNX model

The deployable artifact is `models/player_detector.onnx` plus `models/player_detector.json`
(carries the calibrated confidence threshold and input size — keep them together).

### With the package (sub-pixel decode, abstention built in)

```python
import cv2, json
from dayz_minimap.nn_detector import detect_player_nn

thr = json.load(open("models/player_detector.json"))["conf_threshold"]
det = detect_player_nn(cv2.imread("minimap.png"), "models/player_detector.onnx", conf_threshold=thr)

if det is None:
    print("no player on this minimap")
else:
    # det.angle uses the image convention (0 = +x, clockwise, y down);
    # compass bearing (0 = North, clockwise) = (det.angle + 90) % 360
    print(det.x, det.y, (det.angle + 90) % 360, det.confidence)
```

### Standalone (no package import, coarse decode)

```python
import cv2, numpy as np, json, math

net = cv2.dnn.readNetFromONNX("models/player_detector.onnx")
meta = json.load(open("models/player_detector.json"))

img = cv2.imread("minimap.png")                      # BGR uint8, any square-ish size
h, w = img.shape[:2]
size = meta["input_size"]                            # 448
blob = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
net.setInput(blob.transpose(2, 0, 1)[None])          # NCHW, BGR, [0,1]
out = net.forward()[0]                               # (3, 112, 112): heatmap logits, sin, cos

heat, sin_m, cos_m = out
y, x = divmod(int(heat.argmax()), heat.shape[1])
conf = 1.0 / (1.0 + math.exp(-float(heat[y, x])))
if conf < meta["conf_threshold"]:
    print("no player on this minimap")
else:
    px, py = x / heat.shape[1] * w, y / heat.shape[0] * h
    bearing = math.degrees(math.atan2(float(sin_m[y, x]), float(cos_m[y, x]))) % 360
    print(f"player at ({px:.0f}, {py:.0f}), facing {bearing:.0f}° (0°=N, clockwise), conf {conf:.2f}")
```

## Commands

```bash
uv sync                                   # install (runtime deps: numpy + opencv only)
uv run pytest                             # test suite

# train / compare / export (training dep group: torch, onnx, matplotlib)
uv run python -m training.train --model heatmap --data dataset --epochs 40 --patience 10 \
    --out training/runs/my_run --device auto
uv run python -m training.evaluate --data dataset --checkpoints <best.pt> [<best.pt> ...]
uv run python -m training.export_onnx --checkpoint <best.pt> --out models/player_detector.onnx
uv run python -m training.calibrate --checkpoint <best.pt> --data dataset   # retrofit threshold

# tools
uv run python tools/verify_server.py      # upload-and-detect web UI -> http://127.0.0.1:9001
uv run python tools/review_server.py      # HITL label review     -> http://127.0.0.1:9000
uv run python tools/make_unseen_set.py --angle random --splits all --n 0 --out dataset_unseen_random
```

### Upload-and-detect UI (`tools/verify_server.py`)

Drop any minimap screenshot — it runs the deployed ONNX model through the real runtime path
(`detect_player_nn` / `cv2.dnn`) and draws the detection with confidence, bearing, and
latency. Abstentions show a red badge.

![upload-and-detect UI](docs/img/verify_ui.png)

### HITL review app (`tools/review_server.py`)

Human verification of labels over `dataset/`: a queue sorted by detector uncertainty
(abstentions first), the minimap with the marker overlay (click the hero's center, drag to
set facing), a linked strip of the image's rotated copies, and approve / drop / postpone
actions that write the sidecars.

![HITL review app](docs/img/review_ui.png)

## Datasets

Every image carries a JSON sidecar with the same schema:
`{"image", "width", "height", "marker_px", "player": {present, x, y, angle_deg, confidence},
"source", ...}` — `angle_deg` is a compass bearing (0° = North, clockwise). Generated
sidecars additionally record `source_image`, the exact float `rotation_deg`, and which side
of the canonical split the source came from.

| | | | | |
|---|---|---|---|---|
| ![dataset](docs/img/sample_dataset.png) | ![rot90](docs/img/sample_dataset_rot90.png) | ![unseen45](docs/img/sample_unseen45.png) | ![random](docs/img/sample_unseen_random.png) | ![hardneg](docs/img/sample_hard_negative.png) |
| `dataset/` original | `dataset/` 90° copy | `dataset_unseen` 45° | `dataset_unseen_random` | `dataset_hard_negatives` |

- **`dataset/`** (5,092 pairs, 88 player-absent) — the training corpus. Real minimap
  screenshots from ~320 gameplay recording sessions. Labeled by a vision-agent pipeline
  (`tools/make_overlay.py` renders numbered candidate overlays with a generous cyan filter;
  agents pick the player by index) and then **human-verified** one by one in the HITL
  review app (`tools/review_server.py`) — every sidecar is `source="human"`. Each original
  has three 90/180/270° rotated copies (`tools/rotate_augment.py`) with recalculated
  labels; the train/val split groups by recording session (rotations included) so
  near-duplicate frames never leak across the split.
- **`dataset_unseen`** (33 pairs) — first generalization probe: val-split originals rotated
  **45° clockwise** by `tools/make_unseen_set.py`. The canvas stays the same size; corner
  wedges left empty by the rotation are backfilled with the original image's own corner
  pixels, so there are no black borders to cue on. Labels are transformed through the
  rotation matrix; samples are skipped when the marker would leave the covered area or a
  backfilled corner would re-import a second marker.
- **`dataset_unseen_random`** (1,129 pairs) — the main generalization benchmark: **every**
  original rotated by a per-image random angle from 5–355°, rejecting anything within 5° of
  a multiple of 90 (those rotations exist in training). Built with
  `tools/make_unseen_set.py --angle random --splits all --n 0 --seed 7`. Sidecars are
  tagged `split: train|val` by source origin so content-unseen (val-origin) and
  geometry-only-unseen (train-origin) performance can be reported separately.
- **`dataset_hard_negatives`** (323 pairs, all player-absent) — adversarially mined
  training material: the 19 *train-split* absent originals rotated through 16 random angles
  each (`--absent-only --copies 16`), scored by the deployed model, keeping the copies that
  provoke a peak (conf ≥ 0.02) plus the unrotated originals (`hn0-` prefix). Val-split
  absent images are deliberately excluded so they remain an unbiased precision yardstick.
  Consumed by `training/train.py --extra-data dataset_hard_negatives`, which appends them
  to the train side only.

## How it works

- **Data**: see [Datasets](#datasets); training uses `dataset/` (optionally plus
  `--extra-data` sets), evaluation uses the session-grouped val split and the unseen sets.
- **Model**: encoder-decoder FCN, 448×448 input → 112×112 output: heatmap logits (player
  center) + sin/cos channels (facing). Penalty-reduced focal loss for the heatmap; the
  sin/cos L1 is normalized by positive count (CenterNet convention) so neither head starves.
- **Presence**: the heatmap peak's sigmoid is compared against a threshold calibrated on
  validation data (max-F1) and stored inside the checkpoint and the ONNX sidecar; below it
  the detector abstains.
- A classical HSV/connected-components detector (`src/dayz_minimap/detector.py`) and a
  proposal+crop-CNN hybrid (`training/model_hybrid.py`) exist as compared baselines; the
  heatmap model beat both (see `training/runs/comparison.md`).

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
validation split (~750 images never trained on) and on generated *unseen* sets — copies of
source images rotated by arbitrary angles the model never saw during training:

| dataset | median position err | p95 position err | median angle err | precision / recall |
|---|---|---|---|---|
| validation split (n=752) | **1.46 px** | 3.36 px | **3.07°** | 0.995 / 1.000 |
| unseen, random rotations, val-origin (n=166) | 1.54 px | 3.32 px | 3.45° | 1.000 / 1.000 |
| unseen, fixed 45° (n=33) | 1.66 px | 3.56 px | 3.22° | 1.000 / 1.000 |

### Error distributions

![position error histogram](docs/img/hist_position_error.png)

![angle error histogram](docs/img/hist_angle_error.png)

The angle tail is worth knowing about: ~4% of images exceed 15°, including rare near-180°
flips when the marker's directional arrow is barely resolvable at low resolutions. Position
is unaffected in those cases.

### Examples

Cyan circle + amber arrow = prediction; green cross = human label. Header shows position /
angle error and confidence.

| best | second best |
|---|---|
| ![best](docs/img/result_best.png) | ![best2](docs/img/result_best2.png) |

| median | median |
|---|---|
| ![median](docs/img/result_median.png) | ![median2](docs/img/result_median2.png) |

| second worst | worst |
|---|---|
| ![worst2](docs/img/result_worst2.png) | ![worst](docs/img/result_worst.png) |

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

## How it works

- **Data**: `dataset/` — ~5k human-verified screenshots with sidecar labels
  (`player: {present, x, y, angle_deg}`, bearing convention 0°=N, clockwise), including
  90/180/270° rotated copies. Train/val split is grouped by recording session so
  near-duplicate frames never leak across the split.
- **Model**: encoder-decoder FCN, 448×448 input → 112×112 output: heatmap logits (player
  center) + sin/cos channels (facing). Penalty-reduced focal loss for the heatmap; the
  sin/cos L1 is normalized by positive count (CenterNet convention) so neither head starves.
- **Presence**: the heatmap peak's sigmoid is compared against a threshold calibrated on
  validation data (max-F1) and stored inside the checkpoint and the ONNX sidecar; below it
  the detector abstains.
- A classical HSV/connected-components detector (`src/dayz_minimap/detector.py`) and a
  proposal+crop-CNN hybrid (`training/model_hybrid.py`) exist as compared baselines; the
  heatmap model beat both (see `training/runs/comparison.md`).

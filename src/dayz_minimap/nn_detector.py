"""NN player-marker detector running the exported ONNX model via cv2.dnn.

Runtime counterpart of the heatmap model: the (1,3,112,112) output carries
heatmap logits in channel 0 and sin/cos of the compass bearing in channels
1,2. The model predicts a compass bearing (0 = North/up, clockwise) while
Detection.angle uses the image convention (0 = +x/right, clockwise, y down),
so we convert: image_angle = (bearing_deg - 90) % 360. No torch here — only
numpy + cv2.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from dayz_minimap.detector import Detection

INPUT_SIZE = 448
CONF_THRESHOLD = 0.5

_nets: dict[str, cv2.dnn.Net] = {}


def _load_net(model_path: str) -> cv2.dnn.Net:
    net = _nets.get(model_path)
    if net is None:
        net = cv2.dnn.readNetFromONNX(model_path)
        _nets[model_path] = net
    return net


def decode_heatmap(pred: np.ndarray, conf_threshold: float) -> dict:
    """Numpy port of training.model_heatmap.decode for one image (3, S, S):
    peak argmax + 3x3 sigmoid-weighted centroid refinement."""
    heat = pred[0].astype(np.float32)
    size = heat.shape[-1]
    py, px = (int(v) for v in np.unravel_index(int(heat.argmax()), heat.shape))
    conf = float(1.0 / (1.0 + math.exp(-float(heat[py, px]))))
    y0, y1 = max(py - 1, 0), min(py + 2, size)
    x0, x1 = max(px - 1, 0), min(px + 2, size)
    w = 1.0 / (1.0 + np.exp(-heat[y0:y1, x0:x1]))
    gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    wsum = float(w.sum())
    cx = float((w * gx).sum()) / wsum
    cy = float((w * gy).sum()) / wsum
    s, c = float(pred[1, py, px]), float(pred[2, py, px])
    return {
        "present": conf >= conf_threshold,
        "xy_norm": (cx / size, cy / size),
        "bearing_deg": math.degrees(math.atan2(s, c)) % 360.0,
        "confidence": conf,
    }


def detect_player_nn(
    image_bgr: np.ndarray,
    model_path: str = "models/player_detector.onnx",
    conf_threshold: float = CONF_THRESHOLD,
) -> Detection | None:
    h, w = image_bgr.shape[:2]
    img = cv2.resize(image_bgr, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    blob = np.ascontiguousarray((img.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
    net = _load_net(model_path)
    net.setInput(blob)
    pred = np.asarray(net.forward())  # (1, 3, 112, 112)
    res = decode_heatmap(pred[0], conf_threshold)
    if not res["present"]:
        return None
    angle = (res["bearing_deg"] - 90.0) % 360.0  # compass bearing -> image angle
    return Detection(
        True,
        int(round(res["xy_norm"][0] * w)),
        int(round(res["xy_norm"][1] * h)),
        angle,
        round(res["confidence"], 3),
        w,
        h,
    )

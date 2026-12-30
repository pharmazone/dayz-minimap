"""Hybrid player detector: generous cyan proposals + a small crop-classifier CNN.

find_proposals mirrors tools/make_overlay.py's recall-first cyan mask (wide HSV
range, bottom-right HUD watermark masked). CropNet then scores each proposed
crop for "is the player" and regresses the compass bearing as sin/cos.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from training.dataset import sincos_to_bearing

CROP_SIZE = 32
CONTEXT = 2.5  # crop window = CONTEXT * marker_px, resized to CROP_SIZE
MARKER_RATIO = 0.031
CYAN_LOWER = (80, 55, 60)  # generous, same as tools/make_overlay.py
CYAN_UPPER = (108, 255, 255)


def find_proposals(image_bgr: np.ndarray, expected_px: float) -> list[tuple[float, float]]:
    """Recall-first cyan component centroids; decoys being proposed is fine.

    No HUD-region masking here (unlike tools/make_overlay.py): real markers do
    land in that corner, especially on rotated copies — CropNet rejects the
    watermark instead. For blobs bigger than the disc (marker merged with a
    ring/tail/watermark) the centroid drifts, so the distance-transform peak —
    the fattest point, i.e. the solid disc center — is proposed as well.
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(CYAN_LOWER), np.array(CYAN_UPPER))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    disc_area = math.pi * (expected_px / 2.0) ** 2
    amin, amax = 0.05 * disc_area, 6.0 * disc_area
    smax = 4.0 * expected_px
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    props = []
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a < amin:
            continue
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if a <= amax and bw <= smax and bh <= smax:
            props.append((float(cents[i][0]), float(cents[i][1])))
        if a > 1.5 * disc_area:
            x0 = int(stats[i, cv2.CC_STAT_LEFT])
            y0 = int(stats[i, cv2.CC_STAT_TOP])
            sub = (labels[y0:y0 + bh, x0:x0 + bw] == i).astype(np.uint8)
            dt = cv2.distanceTransform(sub, cv2.DIST_L2, 3)
            yy, xx = np.ogrid[:bh, :bw]
            for _ in range(5):  # up to 5 fat lobes per blob, NMS-spaced
                py, px = np.unravel_index(int(dt.argmax()), dt.shape)
                if dt[py, px] < 0.2 * expected_px:
                    break
                props.append((float(x0 + px), float(y0 + py)))
                dt[(yy - py) ** 2 + (xx - px) ** 2 <= expected_px ** 2] = 0
    return props


def extract_crop(image_bgr: np.ndarray, cx: float, cy: float, window_px: float) -> np.ndarray:
    """Square window centered at (cx,cy), border-replicated, resized to CROP_SIZE."""
    h, w = image_bgr.shape[:2]
    side = max(1, int(round(window_px)))
    x0 = int(round(cx - window_px / 2.0))
    y0 = int(round(cy - window_px / 2.0))
    x1, y1 = x0 + side, y0 + side
    crop = image_bgr[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    pt, pb = max(0, -y0), max(0, y1 - h)
    pl, pr = max(0, -x0), max(0, x1 - w)
    if pt or pb or pl or pr:
        crop = cv2.copyMakeBorder(crop, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
    return cv2.resize(crop, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)


def crops_to_tensor(crops: np.ndarray) -> torch.Tensor:
    """(N,32,32,3) uint8 -> (N,3,32,32) float32 in [0,1]."""
    t = torch.from_numpy(np.ascontiguousarray(crops)).float() / 255.0
    return t.permute(0, 3, 1, 2).contiguous()


def _block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class CropNet(nn.Module):
    """(B,3,32,32) float -> {"logit": (B,), "sincos": (B,2) L2-normalized}."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _block(3, 24), nn.MaxPool2d(2),    # 16
            _block(24, 48), nn.MaxPool2d(2),   # 8
            _block(48, 96), nn.MaxPool2d(2),   # 4
            _block(96, 96), nn.AdaptiveAvgPool2d(1),
        )
        self.logit_head = nn.Linear(96, 1)
        self.sincos_head = nn.Linear(96, 2)

    def forward(self, x: torch.Tensor) -> dict:
        f = self.features(x).flatten(1)
        return {
            "logit": self.logit_head(f).squeeze(1),
            "sincos": F.normalize(self.sincos_head(f), dim=1),
        }


def crop_loss(pred: dict, batch: dict) -> torch.Tensor:
    is_player = batch["is_player"].float()
    bce = F.binary_cross_entropy_with_logits(pred["logit"], is_player)
    cos = F.cosine_similarity(pred["sincos"], batch["sincos"].float(), dim=1)
    ang = ((1.0 - cos) * is_player).sum() / is_player.sum().clamp(min=1.0)
    return bce + ang


@torch.no_grad()
def detect_player_hybrid(
    image_bgr: np.ndarray,
    model: CropNet,
    conf_threshold: float,
    device: str = "cpu",
) -> dict | None:
    h, w = image_bgr.shape[:2]
    expected_px = MARKER_RATIO * min(h, w)
    proposals = find_proposals(image_bgr, expected_px)
    if not proposals:
        return None
    window = CONTEXT * expected_px
    crops = np.stack([extract_crop(image_bgr, cx, cy, window) for cx, cy in proposals])
    was_training = model.training
    model.eval()
    pred = model(crops_to_tensor(crops).to(device))
    if was_training:
        model.train()
    conf = torch.sigmoid(pred["logit"].detach().cpu())
    best = int(conf.argmax())
    if float(conf[best]) < conf_threshold:
        return None
    s, c = (float(v) for v in pred["sincos"][best].detach().cpu())
    return {
        "x": proposals[best][0],
        "y": proposals[best][1],
        "bearing_deg": sincos_to_bearing(s, c),
        "confidence": float(conf[best]),
    }

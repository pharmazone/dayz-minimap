"""Heatmap player-marker model: (B,3,448,448) -> (B,3,112,112).

Output channel 0 = heatmap logits, channels 1,2 = sin,cos of compass bearing.
Ops restricted to Conv/ReLU/BatchNorm/Upsample-nearest/concat so cv2.dnn can
read the ONNX export.
"""

import math

import torch
from torch import nn


def _block(in_ch: int, out_ch: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class HeatmapNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # encoder: 448 -> 224 -> 112 -> 56 -> 28
        self.enc1 = nn.Sequential(_block(3, 16, stride=2), _block(16, 16))
        self.enc2 = nn.Sequential(_block(16, 32, stride=2), _block(32, 32))  # 112
        self.enc3 = nn.Sequential(_block(32, 64, stride=2), _block(64, 64))  # 56
        self.enc4 = nn.Sequential(
            _block(64, 128, stride=2), _block(128, 128), _block(128, 128), _block(128, 128)
        )  # 28
        # decoder: 28 -> 56 -> 112 with nearest upsample + concat skips
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec3 = _block(128, 128)
        self.fuse3 = _block(128 + 64, 128)  # @56, concat enc3
        self.dec2 = _block(128, 64)
        self.fuse2 = _block(64 + 32, 64)  # @112, concat enc2
        self.head = nn.Sequential(_block(64, 64), nn.Conv2d(64, 3, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        d3 = self.fuse3(torch.cat([self.dec3(self.up(e4)), e3], dim=1))
        d2 = self.fuse2(torch.cat([self.dec2(self.up(d3)), e2], dim=1))
        return self.head(d2)


def render_target(
    xy_norm: torch.Tensor,
    present: torch.Tensor,
    out_size: int = 112,
    sigma: float = 2.0,
) -> torch.Tensor:
    """Gaussian heatmap targets (B,1,out,out); all-zeros rows where absent."""
    coords = torch.arange(out_size, dtype=torch.float32, device=xy_norm.device)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    cx = (xy_norm[:, 0] * out_size).view(-1, 1, 1)
    cy = (xy_norm[:, 1] * out_size).view(-1, 1, 1)
    d2 = (gx.unsqueeze(0) - cx) ** 2 + (gy.unsqueeze(0) - cy) ** 2
    g = torch.exp(-d2 / (2.0 * sigma * sigma))
    # focal-loss positives require an exact 1.0 at the nearest-center pixel
    idx = torch.arange(g.shape[0], device=g.device)
    ix = cx.view(-1).round().long().clamp(0, out_size - 1)
    iy = cy.view(-1).round().long().clamp(0, out_size - 1)
    g[idx, iy, ix] = 1.0
    g = g * present.view(-1, 1, 1)
    return g.unsqueeze(1)


def heatmap_loss(pred: torch.Tensor, batch: dict) -> torch.Tensor:
    target = render_target(
        batch["xy"].to(pred.device),
        batch["present"].to(pred.device),
        out_size=pred.shape[-1],
    )
    # penalty-reduced focal loss (CenterNet, Law & Deng)
    p = torch.sigmoid(pred[:, 0:1]).clamp(1e-4, 1 - 1e-4)
    pos = target == 1
    pos_loss = -((1 - p) ** 2 * p.log())[pos].sum()
    neg_loss = -(((1 - target) ** 4) * p**2 * (1 - p).log())[~pos].sum()
    focal = (pos_loss + neg_loss) / pos.sum().clamp(min=1)
    # sin/cos supervised only where the gaussian is strong (implies present:
    # absent rows are all-zero targets).
    mask = (target > 0.3).float()
    sc_target = batch["sincos"].to(pred.device).view(-1, 2, 1, 1)
    l1 = ((pred[:, 1:3] - sc_target).abs() * mask).sum()
    # normalize by num_pos like the focal term (CenterNet convention) — dividing by
    # mask size instead leaves the angle gradients ~30x weaker and they never train
    return focal + l1 / (2.0 * pos.sum()).clamp(min=1.0)


def decode(pred: torch.Tensor, conf_threshold: float) -> list[dict]:
    """Per-image: peak argmax + 3x3 sigmoid-weighted centroid refinement."""
    pred = pred.detach().cpu()
    out = []
    size = pred.shape[-1]
    for img in pred:
        heat = img[0]
        flat_idx = int(heat.argmax())
        py, px = divmod(flat_idx, size)
        conf = float(torch.sigmoid(heat[py, px]))
        y0, y1 = max(py - 1, 0), min(py + 2, size)
        x0, x1 = max(px - 1, 0), min(px + 2, size)
        w = torch.sigmoid(heat[y0:y1, x0:x1])
        gy, gx = torch.meshgrid(
            torch.arange(y0, y1, dtype=torch.float32),
            torch.arange(x0, x1, dtype=torch.float32),
            indexing="ij",
        )
        wsum = float(w.sum())
        cx = float((w * gx).sum()) / wsum
        cy = float((w * gy).sum()) / wsum
        s = float(img[1, py, px])
        c = float(img[2, py, px])
        out.append(
            {
                "present": conf >= conf_threshold,
                "xy_norm": (cx / size, cy / size),
                "bearing_deg": math.degrees(math.atan2(s, c)) % 360.0,
                "confidence": conf,
            }
        )
    return out

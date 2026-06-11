"""Direct-regression player detector: backbone -> global pool -> xy/sincos/presence heads."""

import math

import torch
import torch.nn.functional as F
from torch import nn


def _block(cin: int, cout: int) -> list[nn.Module]:
    # strided conv halves resolution, second conv refines
    return [
        nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    ]


class RegressionNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        widths = [3, 32, 64, 128, 256, 320]  # 448 -> 224 -> 112 -> 56 -> 28 -> 14
        layers: list[nn.Module] = []
        for cin, cout in zip(widths[:-1], widths[1:]):
            layers += _block(cin, cout)
        self.backbone = nn.Sequential(*layers)
        self.xy_head = nn.Linear(widths[-1], 2)
        self.sincos_head = nn.Linear(widths[-1], 2)
        self.presence_head = nn.Linear(widths[-1], 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = self.backbone(x).mean(dim=(2, 3))
        return {
            "xy": torch.sigmoid(self.xy_head(feat)),
            "sincos": F.normalize(self.sincos_head(feat), dim=1),
            "presence": self.presence_head(feat).squeeze(1),
        }


def regression_loss(pred: dict[str, torch.Tensor], batch: dict) -> torch.Tensor:
    present = batch["present"].to(pred["xy"].dtype)
    n_present = present.sum().clamp(min=1.0)

    xy_err = F.smooth_l1_loss(pred["xy"], batch["xy"], reduction="none").sum(dim=1)
    xy_loss = (xy_err * present).sum() / n_present

    cos_sim = (pred["sincos"] * batch["sincos"]).sum(dim=1)
    angle_loss = ((1.0 - cos_sim) * present).sum() / n_present

    presence_loss = F.binary_cross_entropy_with_logits(pred["presence"], present)
    return xy_loss + angle_loss + presence_loss


def decode(pred: dict[str, torch.Tensor], conf_threshold: float) -> list[dict]:
    xy = pred["xy"].detach().cpu()
    sincos = pred["sincos"].detach().cpu()
    conf = torch.sigmoid(pred["presence"]).detach().cpu()
    results = []
    for i in range(xy.shape[0]):
        s, c = float(sincos[i, 0]), float(sincos[i, 1])
        confidence = float(conf[i])
        results.append(
            {
                "present": confidence >= conf_threshold,
                "xy_norm": (float(xy[i, 0]), float(xy[i, 1])),
                "bearing_deg": math.degrees(math.atan2(s, c)) % 360.0,
                "confidence": confidence,
            }
        )
    return results

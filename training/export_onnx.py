"""Export a trained checkpoint to ONNX and verify cv2.dnn parity with torch.

Usage: uv run python -m training.export_onnx --checkpoint training/runs/heatmap/best.pt \
       --out models/player_detector.onnx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from training import model_heatmap, model_regression

TOLERANCE = 1e-3


class _TupleWrap(nn.Module):
    """RegressionNet returns a dict; ONNX export needs tensor outputs."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor):
        out = self.net(x)
        return out["xy"], out["sincos"], out["presence"]


def export(checkpoint: str | Path, out: str | Path) -> float:
    """Export `checkpoint` to ONNX at `out`, then verify cv2.dnn can load the
    file and that its forward matches torch. Returns the max abs difference;
    raises RuntimeError when it exceeds TOLERANCE."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    size = int(ckpt.get("input_size", 448))
    if ckpt["model"] == "heatmap":
        model: nn.Module = model_heatmap.HeatmapNet()
        model.load_state_dict(ckpt["state_dict"])
        output_names = ["output"]
    else:
        inner = model_regression.RegressionNet()
        inner.load_state_dict(ckpt["state_dict"])
        model = _TupleWrap(inner)
        output_names = ["xy", "sincos", "presence"]
    model.eval()

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    x = torch.rand(1, 3, size, size)
    torch.onnx.export(
        model,
        (x,),
        str(out),
        input_names=["input"],
        output_names=output_names,
        opset_version=13,
        dynamo=False,
    )

    with torch.no_grad():
        torch_outs = model(x)
    if torch.is_tensor(torch_outs):
        torch_outs = (torch_outs,)

    net = cv2.dnn.readNetFromONNX(str(out))
    net.setInput(x.numpy())
    cv_outs = [net.forward()] if len(output_names) == 1 else net.forward(output_names)
    diff = max(
        float(np.abs(np.asarray(c).reshape(-1) - t.numpy().reshape(-1)).max())
        for c, t in zip(cv_outs, torch_outs)
    )
    if diff > TOLERANCE:
        raise RuntimeError(f"cv2.dnn output differs from torch by {diff:.6f} (> {TOLERANCE})")
    # Calibrated metadata travels with the artifact (consumed by tools/verify_server.py).
    meta = {
        "conf_threshold": float(ckpt.get("conf_threshold", 0.5)),
        "input_size": size,
        "model": ckpt["model"],
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    return diff


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default="models/player_detector.onnx")
    args = p.parse_args(argv)
    diff = export(args.checkpoint, args.out)
    print(f"wrote {args.out}; cv2.dnn max abs diff vs torch: {diff:.2e}")


if __name__ == "__main__":
    main()

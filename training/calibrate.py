"""Calibrate a checkpoint's presence threshold on the validation split, in place.

Usage: uv run python -m training.calibrate --checkpoint training/runs/heatmap/best.pt --data dataset
"""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from training import dataset
from training.train import (
    INPUT_SIZE,
    build_model,
    calibrate_threshold,
    collect_eval_records,
    pick_device,
    summarize,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", default="dataset")
    p.add_argument("--device", default="cpu")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = pick_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model, _, decode_fn = build_model(ckpt["model"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)

    # identical split to training/evaluate: same load_samples + split_samples defaults
    samples = dataset.load_samples(args.data)
    _, val_samples = dataset.split_samples(samples)
    loader = DataLoader(
        dataset.MinimapDataset(val_samples, input_size=INPUT_SIZE, augment=False),
        batch_size=32,
        shuffle=False,
    )

    records = collect_eval_records(model, decode_fn, loader, device, ckpt["conf_threshold"])
    thr = calibrate_threshold(records)
    for r in records:
        r["pred_present"] = r["confidence"] >= thr
    m = summarize(records)

    old = ckpt["conf_threshold"]
    ckpt["conf_threshold"] = thr
    torch.save(ckpt, args.checkpoint)
    print(f"conf_threshold: {old:.6f} -> {thr:.6f} (rewrote {args.checkpoint})", flush=True)
    for key, value in m.items():
        print(f"{key}: {value:.3f}", flush=True)


if __name__ == "__main__":
    main()

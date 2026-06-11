"""Train the hybrid proposal+CropNet player detector on cyan-candidate crops.

Usage: uv run python -m training.train_hybrid --data dataset --epochs 15 --device cpu
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from training import dataset
from training.train import (
    _jsonable,
    angle_error_deg,
    calibrate_threshold,
    position_error_px,
    should_stop,
    summarize,
)

MARKER_RATIO = 0.031
POS_JITTER_PX = 2.0
NEG_EXCLUDE_MARKERS = 1.5  # exclusion radius around the label, in marker_px units
MAX_PROPOSAL_NEGATIVES = 4
N_POSITIVES = 2


# --- pure helpers (no torch model objects, unit-tested in tests/test_train_hybrid.py) ---


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="dataset")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out", default="training/runs/hybrid")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args(argv)


@dataclass
class CropSpec:
    cx: float
    cy: float
    is_player: float
    sincos: tuple[float, float]


def plan_crops(
    sample: dataset.Sample,
    proposals: list[tuple[float, float]],
    marker_px: float,
    rng: random.Random,
) -> list[CropSpec]:
    """Crop centers + targets for one sample; random background crop comes last."""
    if not sample.present:
        return [CropSpec(px, py, 0.0, (0.0, 0.0)) for px, py in proposals]
    specs = []
    if sample.bearing_deg is not None:
        sc = dataset.bearing_to_sincos(sample.bearing_deg)
        for _ in range(N_POSITIVES):
            specs.append(
                CropSpec(
                    sample.x + rng.uniform(-POS_JITTER_PX, POS_JITTER_PX),
                    sample.y + rng.uniform(-POS_JITTER_PX, POS_JITTER_PX),
                    1.0,
                    sc,
                )
            )
    exclude = NEG_EXCLUDE_MARKERS * marker_px
    far = [p for p in proposals if math.hypot(p[0] - sample.x, p[1] - sample.y) > exclude]
    specs += [CropSpec(px, py, 0.0, (0.0, 0.0)) for px, py in far[:MAX_PROPOSAL_NEGATIVES]]
    for _ in range(20):
        cx = rng.uniform(0.0, sample.width - 1.0)
        cy = rng.uniform(0.0, sample.height - 1.0)
        if math.hypot(cx - sample.x, cy - sample.y) > exclude:
            break
    specs.append(CropSpec(cx, cy, 0.0, (0.0, 0.0)))
    return specs


def build_record(sample: dataset.Sample, det: dict | None) -> dict:
    """train.py-style eval record from one full-image detection (det may be None)."""
    rec = {
        "gt_present": bool(sample.present),
        "pred_present": det is not None,
        "confidence": float(det["confidence"]) if det is not None else 0.0,
        "pos_err": None,
        "ang_err": None,
    }
    if sample.present and det is not None:
        rec["pos_err"] = position_error_px(
            (det["x"] / sample.width, det["y"] / sample.height),
            (sample.x / sample.width, sample.y / sample.height),
            sample.width,
            sample.height,
        )
        if sample.bearing_deg is not None:
            rec["ang_err"] = angle_error_deg(float(det["bearing_deg"]), sample.bearing_deg)
    return rec


def presence_f1(records: list[dict]) -> float:
    tp = sum(1 for r in records if r["gt_present"] and r["pred_present"])
    fp = sum(1 for r in records if not r["gt_present"] and r["pred_present"])
    fn = sum(1 for r in records if r["gt_present"] and not r["pred_present"])
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else 0.0


def should_stop_f1(f1_history: list[float], patience: int) -> bool:
    """Early stop when the best (highest) F1 is `patience` or more epochs in the past."""
    return should_stop([-f for f in f1_history], patience)


def make_checkpoint(state_dict: dict, conf_threshold: float, input_size: int = 32) -> dict:
    return {
        "state_dict": state_dict,
        "model": "hybrid",
        "input_size": input_size,
        "conf_threshold": float(conf_threshold),
    }


def collect_hybrid_records(
    samples: list[dataset.Sample],
    model,
    conf_threshold: float,
    device: str = "cpu",
    detect_fn=None,
) -> list[dict]:
    """Full-image pipeline over samples -> one eval record per image."""
    if detect_fn is None:
        from training import model_hybrid

        detect_fn = model_hybrid.detect_player_hybrid
    records = []
    for s in samples:
        img = cv2.imread(s.path, cv2.IMREAD_COLOR)
        det = None if img is None else detect_fn(img, model, conf_threshold, device=device)
        records.append(build_record(s, det))
    return records


# --- torch wiring (model_hybrid is imported lazily: it is built in parallel) ---


def build_crop_dataset(samples: list[dataset.Sample], seed: int) -> dict:
    """In-memory crop tensors from the train split (one imread per image)."""
    from training import model_hybrid

    rng = random.Random(seed)
    crops, is_player, sincos = [], [], []
    for s in samples:
        img = cv2.imread(s.path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        marker_px = MARKER_RATIO * min(s.height, s.width)
        proposals = model_hybrid.find_proposals(img, marker_px)
        for spec in plan_crops(s, proposals, marker_px, rng):
            crops.append(
                model_hybrid.extract_crop(img, spec.cx, spec.cy, model_hybrid.CONTEXT * marker_px)
            )
            is_player.append(spec.is_player)
            sincos.append(spec.sincos)
    # same uint8 -> float conversion the inference path uses
    x = model_hybrid.crops_to_tensor(np.stack(crops))
    perm = torch.randperm(len(crops), generator=torch.Generator().manual_seed(seed))
    return {
        "image": x[perm],
        "is_player": torch.tensor(is_player)[perm],
        "sincos": torch.tensor(sincos)[perm],
    }


def run_epoch(model, data, batch_size, optimizer, device, generator) -> float:
    from training import model_hybrid

    model.train()
    n = data["image"].shape[0]
    perm = torch.randperm(n, generator=generator)
    total = 0.0
    for i in range(0, n, batch_size):
        idx = perm[i : i + batch_size]
        batch = {
            "is_player": data["is_player"][idx].to(device),
            "sincos": data["sincos"][idx].to(device),
        }
        optimizer.zero_grad()
        loss = model_hybrid.crop_loss(model(data["image"][idx].to(device)), batch)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(idx)
    return total / max(n, 1)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    from training import model_hybrid

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    samples = dataset.load_samples(args.data)
    train_samples, val_samples = dataset.split_samples(samples)
    if args.limit > 0:
        train_samples = train_samples[: args.limit]
        val_samples = val_samples[: min(args.limit, len(val_samples))]

    data = build_crop_dataset(train_samples, args.seed)
    model = model_hybrid.CropNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"model=hybrid params={n_params} device={device.type} "
        f"crops={len(data['is_player'])} (pos={int(data['is_player'].sum())}) "
        f"train={len(train_samples)} val={len(val_samples)}",
        flush=True,
    )

    gen = torch.Generator().manual_seed(args.seed)
    history: list[dict] = []
    f1_history: list[float] = []
    best_f1 = -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = run_epoch(model, data, args.batch_size, optimizer, device, gen)
        model.eval()
        # detect at threshold 0 so every image with proposals yields a confidence,
        # then calibrate the presence threshold on those records
        with torch.no_grad():
            records = collect_hybrid_records(val_samples, model, 0.0, device=args.device)
        thr = calibrate_threshold(records)
        for r in records:
            r["pred_present"] = r["confidence"] >= thr
        m = summarize(records)
        f1 = presence_f1(records)
        f1_history.append(f1)

        if f1 > best_f1:
            best_f1 = f1
            torch.save(
                make_checkpoint(
                    {k: v.cpu() for k, v in model.state_dict().items()},
                    thr,
                    input_size=model_hybrid.CROP_SIZE,
                ),
                out_dir / "best.pt",
            )

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_f1": f1,
            "val_median_pos_err_px": m["median_pos_err_px"],
            "val_median_angle_err_deg": m["median_angle_err_deg"],
            "val_presence_precision": m["presence_precision"],
            "val_presence_recall": m["presence_recall"],
            "conf_threshold": thr,
            "time_sec": time.time() - t0,
        }
        history.append(row)
        (out_dir / "metrics.json").write_text(
            json.dumps([{k: _jsonable(v) for k, v in r.items()} for r in history], indent=2)
        )
        print(
            f"epoch {epoch:02d}/{args.epochs} loss {train_loss:.4f} "
            f"val_pos {m['median_pos_err_px']:.2f}px val_angle {m['median_angle_err_deg']:.2f}deg "
            f"f1 {f1:.3f} prec {m['presence_precision']:.3f} rec {m['presence_recall']:.3f} "
            f"thr {thr:.3f} ({row['time_sec']:.0f}s)",
            flush=True,
        )
        if should_stop_f1(f1_history, args.patience):
            print(f"early stop: no val F1 improvement in {args.patience} epochs", flush=True)
            break

    print(f"best val F1 {best_f1:.3f}, saved {out_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()

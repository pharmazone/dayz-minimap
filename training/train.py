"""Train a player-marker model (heatmap or regression) on the labeled dataset.

Usage: uv run python -m training.train --model heatmap --data dataset --epochs 20
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from training import dataset, model_heatmap, model_regression

INPUT_SIZE = 448
CONF_THRESHOLD = 0.5


# --- pure helpers (no torch objects, unit-tested in tests/test_train_cli.py) ---


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["heatmap", "regression"], required=True)
    p.add_argument("--data", default="dataset")
    p.add_argument("--extra-data", action="append", default=[])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--patience", type=int, default=6)
    args = p.parse_args(argv)
    if args.out is None:
        args.out = f"training/runs/{args.model}"
    return args


def extend_train_samples(train_samples: list, dirs: list[str], load_fn=None) -> list:
    """Train samples plus extras loaded from each dir, in order. Val is never touched."""
    load_fn = load_fn or dataset.load_samples
    return list(train_samples) + [s for d in dirs for s in load_fn(d)]


def angle_error_deg(a: float, b: float) -> float:
    """Circular distance between two bearings, in [0, 180]."""
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def position_error_px(
    pred_xy: tuple[float, float],
    true_xy: tuple[float, float],
    orig_w: int,
    orig_h: int,
) -> float:
    """Euclidean error in original-image pixels between two normalized [0,1] points."""
    return math.hypot(
        (pred_xy[0] - true_xy[0]) * orig_w,
        (pred_xy[1] - true_xy[1]) * orig_h,
    )


def should_stop(val_errors: list[float], patience: int) -> bool:
    """True when the best (lowest) value is `patience` or more epochs in the past."""
    if not val_errors:
        return False
    best = min(range(len(val_errors)), key=val_errors.__getitem__)
    return len(val_errors) - 1 - best >= patience


def summarize(records: list[dict]) -> dict:
    """Aggregate per-image eval records into the metrics both CLIs report."""
    pos = sorted(r["pos_err"] for r in records if r["pos_err"] is not None)
    ang = [r["ang_err"] for r in records if r["ang_err"] is not None]
    tp = sum(1 for r in records if r["gt_present"] and r["pred_present"])
    fp = sum(1 for r in records if not r["gt_present"] and r["pred_present"])
    fn = sum(1 for r in records if r["gt_present"] and not r["pred_present"])
    n_present = tp + fn
    return {
        "median_pos_err_px": statistics.median(pos) if pos else float("inf"),
        "p95_pos_err_px": pos[math.ceil(0.95 * len(pos)) - 1] if pos else float("inf"),
        "median_angle_err_deg": statistics.median(ang) if ang else float("inf"),
        "presence_precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "presence_recall": tp / n_present if n_present else 0.0,
        "abstain_rate_present": fn / n_present if n_present else 0.0,
    }


def calibrate_threshold(records: list[dict], default: float = 0.5) -> float:
    """Presence threshold maximizing F1 on eval records (gt_present vs confidence >= thr).

    Candidates are midpoints between adjacent distinct confidences; ties pick the
    middle tied candidate. Falls back to `default` when records can't separate.
    """
    confs = sorted({float(r["confidence"]) for r in records})
    candidates = [(a + b) / 2.0 for a, b in zip(confs, confs[1:])]
    if not candidates or not any(r["gt_present"] for r in records):
        return default

    def f1(thr: float) -> float:
        tp = sum(1 for r in records if r["gt_present"] and r["confidence"] >= thr)
        fp = sum(1 for r in records if not r["gt_present"] and r["confidence"] >= thr)
        fn = sum(1 for r in records if r["gt_present"] and r["confidence"] < thr)
        return 2 * tp / (2 * tp + fp + fn)

    scores = [f1(c) for c in candidates]
    best = max(scores)
    tied = [c for c, s in zip(candidates, scores) if s == best]
    return tied[len(tied) // 2]


# --- torch wiring ---


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_model(name: str):
    """-> (model, loss_fn(pred, batch), decode_fn(pred, conf_threshold))."""
    if name == "heatmap":
        return model_heatmap.HeatmapNet(), model_heatmap.heatmap_loss, model_heatmap.decode
    return model_regression.RegressionNet(), model_regression.regression_loss, model_regression.decode


def run_train_epoch(model, loader, loss_fn, optimizer, device) -> float:
    model.train()
    total, count = 0.0, 0
    for batch in loader:
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        optimizer.zero_grad()
        loss = loss_fn(model(batch["image"]), batch)
        loss.backward()
        optimizer.step()
        n = batch["image"].shape[0]
        total += loss.item() * n
        count += n
    return total / max(count, 1)


@torch.no_grad()
def collect_eval_records(model, decode_fn, loader, device, conf_threshold) -> list[dict]:
    """Run decode() over a loader; one record per image for summarize()."""
    model.eval()
    records = []
    for batch in loader:
        pred = model(batch["image"].to(device))
        # decode on cpu so numpy conversion inside decode never sees an MPS tensor
        if torch.is_tensor(pred):
            pred = pred.detach().cpu()
        else:
            pred = {k: v.detach().cpu() for k, v in pred.items()}
        for i, det in enumerate(decode_fn(pred, conf_threshold)):
            gt_present = bool(batch["present"][i].item() > 0.5)
            rec = {
                "gt_present": gt_present,
                "pred_present": bool(det["present"]),
                "confidence": float(det["confidence"]),
                "pos_err": None,
                "ang_err": None,
            }
            # errors over all GT-present images (decode always yields a peak),
            # so the val metric exists even when the model abstains everywhere
            if gt_present:
                orig_w = int(batch["orig_w"][i])
                orig_h = int(batch["orig_h"][i])
                gt_xy = (float(batch["xy"][i][0]), float(batch["xy"][i][1]))
                rec["pos_err"] = position_error_px(tuple(det["xy_norm"]), gt_xy, orig_w, orig_h)
                gt_bearing = dataset.sincos_to_bearing(
                    float(batch["sincos"][i][0]), float(batch["sincos"][i][1])
                )
                rec["ang_err"] = angle_error_deg(float(det["bearing_deg"]), gt_bearing)
            records.append(rec)
    return records


def _jsonable(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = pick_device(args.device)
    samples = dataset.load_samples(args.data)
    train_samples, val_samples = dataset.split_samples(samples)
    if args.extra_data:
        n_before = len(train_samples)
        train_samples = extend_train_samples(train_samples, args.extra_data)
        print(
            f"extra train samples: {len(train_samples) - n_before} from {', '.join(args.extra_data)}",
            flush=True,
        )
    if args.limit > 0:
        train_samples = train_samples[: args.limit]
        val_samples = val_samples[: min(args.limit, len(val_samples))]
    train_loader = DataLoader(
        dataset.MinimapDataset(train_samples, input_size=INPUT_SIZE, augment=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
    )
    val_loader = DataLoader(
        dataset.MinimapDataset(val_samples, input_size=INPUT_SIZE, augment=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
    )

    model, loss_fn, decode_fn = build_model(args.model)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"model={args.model} params={n_params} device={device.type} "
        f"train={len(train_samples)} val={len(val_samples)}",
        flush=True,
    )

    history: list[dict] = []
    val_errors: list[float] = []
    best_err = float("inf")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = run_train_epoch(model, train_loader, loss_fn, optimizer, device)
        scheduler.step()
        records = collect_eval_records(model, decode_fn, val_loader, device, CONF_THRESHOLD)
        thr = calibrate_threshold(records)
        for r in records:
            r["pred_present"] = r["confidence"] >= thr
        m = summarize(records)
        val_errors.append(m["median_pos_err_px"])

        if m["median_pos_err_px"] < best_err:
            best_err = m["median_pos_err_px"]
            torch.save(
                {
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "model": args.model,
                    "input_size": INPUT_SIZE,
                    "conf_threshold": thr,
                },
                out_dir / "best.pt",
            )

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_median_pos_err_px": m["median_pos_err_px"],
            "val_median_angle_err_deg": m["median_angle_err_deg"],
            "val_presence_precision": m["presence_precision"],
            "val_presence_recall": m["presence_recall"],
            "lr": scheduler.get_last_lr()[0],
            "time_sec": time.time() - t0,
        }
        history.append(row)
        (out_dir / "metrics.json").write_text(
            json.dumps([{k: _jsonable(v) for k, v in r.items()} for r in history], indent=2)
        )
        print(
            f"epoch {epoch:02d}/{args.epochs} loss {train_loss:.4f} "
            f"val_pos {m['median_pos_err_px']:.2f}px val_angle {m['median_angle_err_deg']:.2f}deg "
            f"prec {m['presence_precision']:.3f} rec {m['presence_recall']:.3f} "
            f"thr {thr:.3f} ({row['time_sec']:.0f}s)",
            flush=True,
        )
        if should_stop(val_errors, args.patience):
            print(f"early stop: no val improvement in {args.patience} epochs", flush=True)
            break

    print(f"best val_pos {best_err:.2f}px, saved {out_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()

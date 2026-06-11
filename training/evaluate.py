"""Compare trained checkpoints side by side on the shared validation split.

Usage: uv run python -m training.evaluate --data dataset \
    --checkpoints training/runs/heatmap/best.pt training/runs/regression/best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from training import dataset
from training.train import INPUT_SIZE, build_model, collect_eval_records, pick_device, summarize

METRIC_ROWS = [
    ("median_pos_err_px", "median position error (px)", "{:.2f}"),
    ("p95_pos_err_px", "p95 position error (px)", "{:.2f}"),
    ("median_angle_err_deg", "median angle error (deg)", "{:.2f}"),
    ("presence_precision", "presence precision", "{:.3f}"),
    ("presence_recall", "presence recall", "{:.3f}"),
    ("abstain_rate_present", "abstain rate (present images)", "{:.3f}"),
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="dataset")
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def eval_pipeline(model_name: str) -> str:
    """Hybrid checkpoints are scored with the full-image proposal pipeline."""
    return "hybrid" if model_name == "hybrid" else "decode"


def hybrid_records(ckpt: dict, val_samples: list, device: torch.device) -> list[dict]:
    """detect_player_hybrid over the val split; pred_present at the checkpoint threshold."""
    from training import model_hybrid
    from training.train_hybrid import collect_hybrid_records

    model = model_hybrid.CropNet()
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    # threshold 0 keeps confidence/position for every image with proposals
    with torch.no_grad():
        records = collect_hybrid_records(val_samples, model, 0.0, device=str(device))
    for r in records:
        r["pred_present"] = r["confidence"] >= ckpt["conf_threshold"]
    return records


def format_table(names: list[str], metrics: list[dict]) -> str:
    lines = [
        "| metric | " + " | ".join(names) + " |",
        "|---" * (len(names) + 1) + "|",
    ]
    for key, label, fmt in METRIC_ROWS:
        cells = " | ".join(fmt.format(m[key]) for m in metrics)
        lines.append(f"| {label} | {cells} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = pick_device(args.device)
    # identical split to training: same load_samples + split_samples defaults
    samples = dataset.load_samples(args.data)
    _, val_samples = dataset.split_samples(samples)
    loader = DataLoader(
        dataset.MinimapDataset(val_samples, input_size=INPUT_SIZE, augment=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
    )

    names: list[str] = []
    results: list[dict] = []
    for path in args.checkpoints:
        ckpt = torch.load(path, map_location="cpu")
        print(
            f"evaluating {path} (model={ckpt['model']}, "
            f"conf_threshold={ckpt['conf_threshold']}) on {len(val_samples)} val images",
            flush=True,
        )
        if eval_pipeline(ckpt["model"]) == "hybrid":
            records = hybrid_records(ckpt, val_samples, device)
        else:
            model, _, decode_fn = build_model(ckpt["model"])
            model.load_state_dict(ckpt["state_dict"])
            model.to(device)
            records = collect_eval_records(model, decode_fn, loader, device, ckpt["conf_threshold"])
        results.append(summarize(records))
        names.append(ckpt["model"] if ckpt["model"] not in names else str(path))

    table = format_table(names, results)
    print()
    print(table, flush=True)
    out = Path("training/runs/comparison.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        f"# Checkpoint comparison\n\nval split: {len(val_samples)} images\n\n{table}\n"
    )
    print(f"\nwrote {out}", flush=True)


if __name__ == "__main__":
    main()

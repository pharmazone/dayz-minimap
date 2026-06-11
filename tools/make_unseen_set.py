"""Unseen-data generator: arbitrary-angle clockwise rotations of dataset originals.

Usage: uv run python tools/make_unseen_set.py [--n 40] [--out dataset_unseen]
       [--seed 42] [--data dataset] [--angle 45 | --angle random] [--splits val|all]
       [--absent-only] [--copies 1]

Training data only contains 90/180/270 rotations, so off-axis copies are geometry
the model has never seen. ``--angle random`` draws a per-image angle uniformly from
[5, 355], rejecting anything within 5 degrees of a multiple of 90, seeded by
(--seed, image index) so reruns reproduce. ``--n 0`` means all eligible originals.
The image is rotated about the canvas center on the same canvas; the four corner
wedges the rotated content doesn't reach are filled with the original image's
pixels at those coordinates. Samples whose rotated label would be unreliable
(marker too close to a corner wedge, before or after rotation) are skipped rather
than written. ``--absent-only`` rotates player-absent originals instead: no label
transform and no skip rules, just rotation + corner backfill. ``--copies N`` writes
N rotations per source; with N > 1 names gain a ``c<copy>`` tag and random angles
are seeded per copy.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.dataset import load_samples, split_samples  # noqa: E402

ROT_DEG = 45.0
_ROT_PREFIXES = ("90-", "180-", "270-")


def rotation_matrix(w, h, angle=ROT_DEG):
    """Forward map of an `angle`-degree clockwise rotation about the canvas center."""
    return cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), -angle, 1.0)


def random_angle(seed, index, copy=None):
    """Uniform in [5, 355] degrees, rejecting within 5 degrees of a multiple of 90.
    Deterministic per (seed, image index) or per (seed, image index, copy)."""
    rng = random.Random(f"{seed}:{index}" if copy is None else f"{seed}:{index}:{copy}")
    while True:
        a = rng.uniform(5.0, 355.0)
        if min(a % 90.0, 90.0 - a % 90.0) >= 5.0:
            return a


def parse_angle(value):
    return value if value == "random" else float(value)


def transform_point(M, x, y):
    p = M @ np.array([x, y, 1.0])
    return float(p[0]), float(p[1])


def rotate_with_corner_fill(image, M):
    """Rotate on the same canvas; uncovered corner wedges keep the original pixels.
    Returns (output, coverage_mask) where mask >= 128 marks rotated content."""
    h, w = image.shape[:2]
    rotated = cv2.warpAffine(image, M, (w, h))
    mask = cv2.warpAffine(np.full((h, w), 255, np.uint8), M, (w, h))
    out = np.where(mask[:, :, None] >= 128, rotated, image)
    return out, mask


def erode_mask(mask, marker_px):
    r = math.ceil(marker_px / 2) + 2
    return cv2.erode(mask, np.ones((2 * r + 1, 2 * r + 1), np.uint8))


def safe_label(M, eroded, x, y):
    """New (x, y) if the rotated label is trustworthy, else None (skip)."""
    h, w = eroded.shape
    nx, ny = transform_point(M, x, y)
    ix, iy = round(nx), round(ny)
    if not (0 <= ix < w and 0 <= iy < h) or eroded[iy, ix] < 128:
        return None  # rotated marker doesn't fully sit in rotated content
    if eroded[round(y), round(x)] < 128:
        return None  # original marker pixels would be pasted back into a corner
    return nx, ny


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=40,
                    help="number of originals to sample (0 = all eligible)")
    ap.add_argument("--out", type=Path, default=ROOT / "dataset_unseen")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data", type=Path, default=ROOT / "dataset")
    ap.add_argument("--angle", type=parse_angle, default=ROT_DEG,
                    help='clockwise rotation in degrees, or "random"')
    ap.add_argument("--splits", choices=("val", "all"), default="val")
    ap.add_argument("--absent-only", action="store_true",
                    help="rotate player-absent originals (no labels, no skip rules)")
    ap.add_argument("--copies", type=int, default=1,
                    help="rotations to write per source image")
    args = ap.parse_args(argv)

    samples = load_samples(args.data)
    _, val = split_samples(samples)
    val_paths = {s.path for s in val}
    pool = [s for s in (samples if args.splits == "all" else val)
            if s.present != args.absent_only
            and not Path(s.path).name.startswith(_ROT_PREFIXES)]
    picks = (pool if args.n == 0
             else random.Random(args.seed).sample(pool, min(args.n, len(pool))))

    args.out.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    for i, s in enumerate(picks):
        img_path = Path(s.path)
        meta = json.loads(img_path.with_suffix(".json").read_text())
        image = cv2.imread(str(img_path))
        h, w = image.shape[:2]
        for c in range(args.copies):
            if args.angle == "random":
                angle = random_angle(args.seed, i, c if args.copies > 1 else None)
            else:
                angle = args.angle
            M = rotation_matrix(w, h, angle)
            out_img, mask = rotate_with_corner_fill(image, M)
            label = json.loads(json.dumps(meta))  # deep copy
            p = label["player"]
            if args.absent_only:
                p["present"], p["x"], p["y"], p["angle_deg"] = False, None, None, None
            else:
                marker_px = meta.get("marker_px") or 0.031 * min(w, h)
                new_xy = safe_label(M, erode_mask(mask, marker_px), p["x"], p["y"])
                if new_xy is None:
                    skipped += 1
                    continue
                p["x"], p["y"] = round(new_xy[0], 2), round(new_xy[1], 2)
                if p.get("angle_deg") is not None:
                    p["angle_deg"] = (p["angle_deg"] + angle) % 360
            tag = f"c{c}-" if args.copies > 1 else ""
            name = f"{int(round(angle))}-{tag}{img_path.stem}.png"
            label["image"] = name
            label["source"] = "derived"
            label["needs_review"] = False
            label["source_image"] = img_path.name
            label["rotation_deg"] = angle
            label["split"] = "val" if s.path in val_paths else "train"
            cv2.imwrite(str(args.out / name), out_img)
            (args.out / name).with_suffix(".json").write_text(json.dumps(label))
            written += 1
    print(f"written {written}, skipped {skipped}")


if __name__ == "__main__":
    main()

"""Unseen-data generator: 45-degree clockwise rotations of val-split originals.

Usage: uv run python tools/make_unseen_set.py [--n 40] [--out dataset_unseen]
       [--seed 42] [--data dataset]

Training data only contains 90/180/270 rotations, so 45-degree copies are images
the model has never seen. The image is rotated about the canvas center on the same
canvas; the four corner wedges the rotated content doesn't reach are filled with
the original image's pixels at those coordinates. Samples whose rotated label would
be unreliable (marker too close to a corner wedge, before or after rotation) are
skipped rather than written.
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

ROT_DEG = 45
_ROT_PREFIXES = ("90-", "180-", "270-")


def rotation_matrix(w, h):
    """Forward map of a 45-degree clockwise rotation about the canvas center."""
    return cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), -ROT_DEG, 1.0)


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
    ap.add_argument("--n", type=int, default=40, help="number of val originals to sample")
    ap.add_argument("--out", type=Path, default=ROOT / "dataset_unseen")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data", type=Path, default=ROOT / "dataset")
    args = ap.parse_args(argv)

    _, val = split_samples(load_samples(args.data))
    pool = [s for s in val
            if s.present and not Path(s.path).name.startswith(_ROT_PREFIXES)]
    picks = random.Random(args.seed).sample(pool, min(args.n, len(pool)))

    args.out.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    for s in picks:
        img_path = Path(s.path)
        meta = json.loads(img_path.with_suffix(".json").read_text())
        image = cv2.imread(str(img_path))
        h, w = image.shape[:2]
        M = rotation_matrix(w, h)
        out_img, mask = rotate_with_corner_fill(image, M)
        marker_px = meta.get("marker_px") or 0.031 * min(w, h)
        new_xy = safe_label(M, erode_mask(mask, marker_px),
                            meta["player"]["x"], meta["player"]["y"])
        if new_xy is None:
            skipped += 1
            continue
        label = json.loads(json.dumps(meta))  # deep copy
        name = f"45-{img_path.stem}.png"
        label["image"] = name
        p = label["player"]
        p["x"], p["y"] = round(new_xy[0], 2), round(new_xy[1], 2)
        if p.get("angle_deg") is not None:
            p["angle_deg"] = (p["angle_deg"] + ROT_DEG) % 360
        label["source"] = "derived"
        label["needs_review"] = False
        label["source_image"] = img_path.name
        label["rotation_deg"] = ROT_DEG
        cv2.imwrite(str(args.out / name), out_img)
        (args.out / name).with_suffix(".json").write_text(json.dumps(label))
        written += 1
    print(f"written {written}, skipped {skipped}")


if __name__ == "__main__":
    main()

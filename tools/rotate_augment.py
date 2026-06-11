"""Data augmentation: rotate labeled minimap screenshots by 90/180/270 clockwise.

Usage: uv run python tools/rotate_augment.py <image.png> [<image2.png> ...] [--out DIR]

Each input PNG must have a <stem>.json label sidecar next to it. For every input,
all three rotations are written to --out (default <repo-root>/sources_rotated) as
<rot>-<stem>.png / <rot>-<stem>.json with x/y/angle_deg recalculated. The sidecar
angle is a compass bearing (0 = North, clockwise), so a clockwise image rotation
simply adds to it.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent

CV2_ROTATE = {90: cv2.ROTATE_90_CLOCKWISE,
              180: cv2.ROTATE_180,
              270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def rotate_point(x, y, w, h, rot):
    """Map pixel (x, y) of a w-by-h image to its coords after rotating the image
    clockwise by `rot` degrees (matches cv2.rotate exactly, off-by-ones included)."""
    if rot == 90:
        return h - 1 - y, x
    if rot == 180:
        return w - 1 - x, h - 1 - y
    if rot == 270:
        return y, w - 1 - x
    raise ValueError(f"rot must be 90, 180 or 270, got {rot}")


def rotate_bearing(angle_deg, rot):
    """Clockwise image rotation adds to a clockwise compass bearing."""
    return (angle_deg + rot) % 360


def rotate_sidecar(sidecar, rot, w, h, new_image, source_image):
    """Copy of `sidecar` with image/size/player transformed for the rotation."""
    out = json.loads(json.dumps(sidecar))   # deep copy
    out["image"] = new_image
    out["width"], out["height"] = (h, w) if rot in (90, 270) else (w, h)
    p = out["player"]
    if p.get("present") and p.get("x") is not None:
        p["x"], p["y"] = rotate_point(p["x"], p["y"], w, h, rot)
        if p.get("angle_deg") is not None:
            p["angle_deg"] = rotate_bearing(p["angle_deg"], rot)
    out["source_image"] = source_image
    out["rotation_deg"] = rot
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("images", nargs="+", type=Path, help="labeled source PNGs")
    ap.add_argument("--out", type=Path, default=ROOT / "sources_rotated",
                    help="output directory (default: <repo-root>/sources_rotated)")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    failures = 0
    for img_path in args.images:
        sidecar_path = img_path.with_suffix(".json")
        if not sidecar_path.exists():
            print(f"error: missing label sidecar {sidecar_path}", file=sys.stderr)
            failures += 1
            continue
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"error: unreadable image {img_path}", file=sys.stderr)
            failures += 1
            continue
        sidecar = json.loads(sidecar_path.read_text())
        h, w = image.shape[:2]
        for rot, code in CV2_ROTATE.items():
            png = args.out / f"{rot}-{img_path.stem}.png"
            cv2.imwrite(str(png), cv2.rotate(image, code))
            print(f"wrote {png}")
            label = rotate_sidecar(sidecar, rot, w, h, png.name, img_path.name)
            jsn = png.with_suffix(".json")
            jsn.write_text(json.dumps(label))
            print(f"wrote {jsn}")
    if failures:
        sys.exit(f"error: {failures} input(s) skipped")


if __name__ == "__main__":
    main()

"""Result-image renderer: ground truth vs deployed NN prediction, side by side.

Usage: uv run python tools/make_result_images.py [--data dataset_unseen_random]
       [--out results] [--n 6] [--seed 42] [--model models/player_detector.onnx]
       [--files 45-1132.png ...]

``--n 0`` renders every PNG in --data. Besides the composites, a full run writes
``metrics.csv`` (one row per image) into --out and prints a summary block with
median/p95 position error, angle error, and the presence confusion counts.
Sample runs (--n / --files) leave an existing metrics.csv untouched.

Each output image: left — the original with a yellow rectangle around the zoom
region; right — a nearest-neighbor zoom of that region with the labeled marker
in red (dot + 15 px arrow at original-image scale, showing the bearing) and the
prediction drawn on top in blue, then a text block with the label values, the
predicted values, and the differences in pixels/degrees and percents. The panel
bottom carries two red-to-green percentile gauges ranking this image's position
and angle error against the whole dataset (marker toward the green end = better
than most). The reference distribution is the existing ``metrics.csv`` in --out
when present, else the current run itself.
"""
import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dayz_minimap.nn_detector import decode_heatmap  # noqa: E402

ARROW_PX = 15.0     # arrow length in original-image pixels
ZOOM_PAD = 40       # original-image pixels of padding around the two markers
ZOOM_CANVAS = 384   # zoomed crop is resized to this square
LEFT_H = 720        # left panel (original) is scaled to this height
TEXT_BG = (26, 26, 26)
GT_COLOR = (0, 0, 255)      # red (BGR)
PRED_COLOR = (255, 96, 0)   # blue (BGR)


def load_model(model_path: Path):
    meta = json.loads(model_path.with_suffix(".json").read_text())
    return cv2.dnn.readNetFromONNX(str(model_path)), meta


def predict(net, meta, image) -> dict:
    """Float-precision prediction: x/y in original px, compass bearing, confidence."""
    size = meta.get("input_size", 448)
    h, w = image.shape[:2]
    img = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    blob = np.ascontiguousarray((img.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
    net.setInput(blob)
    pred = np.asarray(net.forward())[0]
    res = decode_heatmap(pred, meta["conf_threshold"])
    return {
        "present": res["present"],
        "x": res["xy_norm"][0] * w,
        "y": res["xy_norm"][1] * h,
        "bearing": res["bearing_deg"],
        "confidence": res["confidence"],
    }


def bearing_vec(deg: float) -> tuple[float, float]:
    """Compass bearing (0 = up/North, clockwise) -> image-space unit vector."""
    r = math.radians(deg)
    return math.sin(r), -math.cos(r)


def angle_diff(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def zoom_region(points, w, h) -> tuple[int, int, int]:
    """Square (x0, y0, side) around the points with padding, clamped to the image."""
    if not points:
        side = min(w, h) // 3
        return (w - side) // 2, (h - side) // 2, side
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    side = math.ceil(max(max(xs) - min(xs), max(ys) - min(ys)) + 2 * ZOOM_PAD)
    side = min(side, w, h)
    x0 = int(round((min(xs) + max(xs)) / 2 - side / 2))
    y0 = int(round((min(ys) + max(ys)) / 2 - side / 2))
    return max(0, min(x0, w - side)), max(0, min(y0, h - side)), side


def draw_marker(canvas, x, y, bearing, color, zf, dot_r):
    cx, cy = int(round(x * zf)), int(round(y * zf))
    if bearing is not None:
        dx, dy = bearing_vec(bearing)
        tip = (int(round(cx + dx * ARROW_PX * zf)), int(round(cy + dy * ARROW_PX * zf)))
        cv2.arrowedLine(canvas, (cx, cy), tip, color, 2, cv2.LINE_AA, tipLength=0.22)
    cv2.circle(canvas, (cx, cy), dot_r, color, -1, cv2.LINE_AA)


def fmt(v, spec="{:.1f}", none="--"):
    return none if v is None else spec.format(v)


def info_lines(name, w, h, gt, pred) -> list[tuple[str, tuple[int, int, int]]]:
    white, grey = (235, 235, 235), (160, 160, 160)
    lines = [(name, white), (f"image {w}x{h} px", grey), ("", white)]
    if gt.get("present"):
        lines.append((f"label  x={fmt(gt['x'])}  y={fmt(gt['y'])}  "
                      f"angle={fmt(gt.get('angle_deg'))} deg", (90, 90, 235)))
    else:
        lines.append(("label  player absent", (90, 90, 235)))
    if pred["present"]:
        lines.append((f"pred   x={pred['x']:.1f}  y={pred['y']:.1f}  "
                      f"angle={pred['bearing']:.1f} deg", (235, 150, 60)))
    else:
        lines.append(("pred   abstained", (235, 150, 60)))
    lines.append((f"conf   {pred['confidence']:.3f}", grey))
    lines.append(("", white))
    if gt.get("present") and pred["present"]:
        dx, dy = pred["x"] - gt["x"], pred["y"] - gt["y"]
        dist = math.hypot(dx, dy)
        lines += [
            (f"dx     {dx:+.2f} px  ({dx / w * 100:+.2f}% of width)", white),
            (f"dy     {dy:+.2f} px  ({dy / h * 100:+.2f}% of height)", white),
            (f"dist   {dist:.2f} px  ({dist / min(w, h) * 100:.2f}% of min side)", white),
        ]
        if gt.get("angle_deg") is not None:
            da = angle_diff(pred["bearing"], gt["angle_deg"])
            lines.append((f"dangle {da:+.2f} deg  ({abs(da) / 360 * 100:.2f}% of 360)", white))
    elif gt.get("present") != pred["present"]:
        lines.append(("presence mismatch", (60, 60, 235)))
    else:
        lines.append(("correct abstention", (100, 200, 100)))
    return lines


def draw_gauge(canvas, y, label, frac):
    """Red-to-green bar with a white marker at `frac` (1.0 = green end = best)."""
    x, w, h = 10, canvas.shape[1] - 20, 12
    cv2.putText(canvas, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (235, 235, 235), 1, cv2.LINE_AA)
    hsv = np.zeros((1, w, 3), np.uint8)
    hsv[0, :, 0] = np.linspace(0, 60, w).astype(np.uint8)  # OpenCV hue: 0=red, 60=green
    hsv[0, :, 1:] = (210, 220)
    canvas[y + 6:y + 6 + h, x:x + w] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    mx = x + int(round(frac * (w - 1)))
    cv2.rectangle(canvas, (mx - 1, y + 3), (mx + 1, y + 6 + h + 2), (255, 255, 255), -1)


def render(image, gt, pred, name, gauges=()) -> np.ndarray:
    h, w = image.shape[:2]
    points = [(gt["x"], gt["y"])] if gt.get("present") else []
    if pred["present"]:
        points.append((pred["x"], pred["y"]))
    x0, y0, side = zoom_region(points, w, h)
    zf = ZOOM_CANVAS / side

    zoom = cv2.resize(image[y0:y0 + side, x0:x0 + side], (ZOOM_CANVAS, ZOOM_CANVAS),
                      interpolation=cv2.INTER_NEAREST)
    if gt.get("present"):
        draw_marker(zoom, gt["x"] - x0, gt["y"] - y0, gt.get("angle_deg"), GT_COLOR, zf, 5)
    if pred["present"]:
        draw_marker(zoom, pred["x"] - x0, pred["y"] - y0, pred["bearing"], PRED_COLOR, zf, 3)

    left = image.copy()
    cv2.rectangle(left, (x0, y0), (x0 + side, y0 + side), (0, 255, 255), 2)
    left = cv2.resize(left, (int(round(w * LEFT_H / h)), LEFT_H), interpolation=cv2.INTER_AREA)

    right = np.full((LEFT_H, ZOOM_CANVAS, 3), TEXT_BG, np.uint8)
    right[:ZOOM_CANVAS] = zoom
    ty = ZOOM_CANVAS + 26
    for i, (text, color) in enumerate(info_lines(name, w, h, gt, pred)):
        scale = 0.36 if i == 0 else 0.42  # file names are long; keep them inside the column
        cv2.putText(right, text, (10, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        ty += 21
    for i, (label, frac) in enumerate(gauges):
        draw_gauge(right, LEFT_H - 40 * (len(gauges) - i), label, frac)
    return np.hstack([left, np.full((LEFT_H, 4, 3), TEXT_BG, np.uint8), right])


CSV_FIELDS = ["image", "gt_present", "pred_present", "confidence", "gt_x", "gt_y",
              "gt_angle", "pred_x", "pred_y", "pred_angle", "dx", "dy", "dist", "angle_err"]


def load_reference(out_dir: Path) -> tuple[list[float], list[float]]:
    """Dist/angle error distributions from a previous full run's metrics.csv."""
    path = out_dir / "metrics.csv"
    if not path.exists():
        return [], []
    rows = list(csv.DictReader(path.open()))
    return ([float(r["dist"]) for r in rows if r["dist"]],
            [float(r["angle_err"]) for r in rows if r["angle_err"]])


def summarize(rows: list[dict]) -> str:
    tp = [r for r in rows if r["gt_present"] and r["pred_present"]]
    fn = sum(1 for r in rows if r["gt_present"] and not r["pred_present"])
    fp = sum(1 for r in rows if not r["gt_present"] and r["pred_present"])
    tn = sum(1 for r in rows if not r["gt_present"] and not r["pred_present"])
    lines = [f"images {len(rows)}: detected {len(tp)}, abstained-on-present {fn}, "
             f"fired-on-absent {fp}, correct-abstain {tn}"]
    if tp:
        d = np.array([r["dist"] for r in tp])
        lines.append(f"position err px: median {np.median(d):.2f}  "
                     f"p95 {np.percentile(d, 95):.2f}  max {d.max():.2f}")
        a = np.array([r["angle_err"] for r in tp if r["angle_err"] is not None])
        if a.size:
            lines.append(f"angle err deg:   median {np.median(a):.2f}  "
                         f"p95 {np.percentile(a, 95):.2f}  max {a.max():.2f}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=ROOT / "dataset_unseen_random")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--n", type=int, default=6, help="random sample size (0 = all images)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "player_detector.onnx")
    ap.add_argument("--files", nargs="*", help="specific PNG names in --data (overrides --n)")
    args = ap.parse_args(argv)

    pngs = sorted(args.data.glob("*.png"))
    if args.files:
        picks = [args.data / f for f in args.files]
    elif args.n == 0:
        picks = pngs
    else:
        picks = random.Random(args.seed).sample(pngs, min(args.n, len(pngs)))

    net, meta = load_model(args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    ref_dists, ref_angles = load_reference(args.out)

    records, rows = [], []
    for path in picks:  # pass 1: predict everything (the gauges need the distribution)
        image = cv2.imread(str(path))
        sidecar = path.with_suffix(".json")
        if image is None or not sidecar.exists():
            print(f"{path.name}: skipped (missing image or sidecar)")
            continue
        gt = json.loads(sidecar.read_text())["player"]
        pred = predict(net, meta, image)
        row = {
            "image": path.name,
            "gt_present": bool(gt.get("present")),
            "pred_present": pred["present"],
            "confidence": round(pred["confidence"], 4),
            "gt_x": gt.get("x"), "gt_y": gt.get("y"), "gt_angle": gt.get("angle_deg"),
            "pred_x": round(pred["x"], 2), "pred_y": round(pred["y"], 2),
            "pred_angle": round(pred["bearing"], 2),
            "dx": None, "dy": None, "dist": None, "angle_err": None,
        }
        if gt.get("present") and pred["present"]:
            row["dx"] = round(pred["x"] - gt["x"], 2)
            row["dy"] = round(pred["y"] - gt["y"], 2)
            row["dist"] = round(math.hypot(row["dx"], row["dy"]), 2)
            if gt.get("angle_deg") is not None:
                row["angle_err"] = round(abs(angle_diff(pred["bearing"], gt["angle_deg"])), 2)
            print(f"{path.name}: dist={row['dist']:.2f}px "
                  f"angle_err={fmt(row['angle_err'], '{:.2f}')}deg "
                  f"conf={pred['confidence']:.3f}")
        else:
            print(f"{path.name}: gt_present={row['gt_present']} "
                  f"pred_present={pred['present']} conf={pred['confidence']:.3f}")
        records.append((path, gt, pred, row))
        rows.append(row)

    if not ref_dists:
        ref_dists = [r["dist"] for r in rows if r["dist"] is not None]
        ref_angles = [r["angle_err"] for r in rows if r["angle_err"] is not None]
    dist_arr, angle_arr = np.array(ref_dists), np.array(ref_angles)

    for path, gt, pred, row in records:  # pass 2: render with percentile gauges
        gauges = []
        if row["dist"] is not None and dist_arr.size:
            pct = float((dist_arr > row["dist"]).mean() * 100)
            gauges.append((f"distance: better than {pct:.0f}% of dataset", pct / 100))
        if row["angle_err"] is not None and angle_arr.size:
            pct = float((angle_arr > row["angle_err"]).mean() * 100)
            gauges.append((f"angle:    better than {pct:.0f}% of dataset", pct / 100))
        image = cv2.imread(str(path))
        cv2.imwrite(str(args.out / f"{path.stem}_result.png"),
                    render(image, gt, pred, path.name, gauges))

    if rows:
        if args.n == 0 and not args.files:  # samples must not clobber the full-run csv
            with (args.out / "metrics.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            print(f"metrics -> {args.out / 'metrics.csv'}")
        print(f"\n{summarize(rows)}")


if __name__ == "__main__":
    main()

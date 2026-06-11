"""Build a montage from label sidecars so a human can verify them at a glance.

Usage: python tools/verify_labels.py <out_png> [max_n]
For each sources/<stem>.json, draws the labeled player point (+facing arrow) on the
image, zoomed around the marker, tiled into a grid. Absent labels get a red 'X' tile.
"""
import glob
import json
import math
import os
import sys

import cv2
import numpy as np

SRC = "/Users/oleksii_myrnyi/projects/DayZ/sources"


def tile_for(stem):
    img = cv2.imread(os.path.join(SRC, stem + ".png"))
    meta = json.load(open(os.path.join(SRC, stem + ".json")))
    p = meta.get("player", {})
    h, w = img.shape[:2]
    if not p.get("present"):
        t = cv2.resize(img, (160, 160))
        cv2.line(t, (0, 0), (159, 159), (0, 0, 255), 2)
        cv2.line(t, (159, 0), (0, 159), (0, 0, 255), 2)
        label = f"{stem[:10]} ABSENT"
    else:
        x, y = int(p["x"]), int(p["y"])
        half = 32
        x0, y0 = max(0, x - half), max(0, y - half)
        crop = img[y0:y + half, x0:x + half].copy()
        crop = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_NEAREST)
        sx, sy = 160 / max(1, crop.shape[1]), 160 / max(1, crop.shape[0])
        cx, cy = int((x - x0)), int((y - y0))
        # scale marker pos into the 160 tile
        cx, cy = int(cx * (160 / (2 * half))), int(cy * (160 / (2 * half)))
        cv2.drawMarker(crop, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 18, 1)
        ang = p.get("angle_deg")
        if ang is not None:
            a = math.radians(ang - 90)  # 0=up
            cv2.arrowedLine(crop, (cx, cy),
                            (int(cx + 26 * math.cos(a)), int(cy + 26 * math.sin(a))),
                            (0, 255, 255), 1, tipLength=0.4)
        rv = "!" if meta.get("needs_review") else ""
        label = f"{stem[:9]} c{p.get('confidence','?')}{rv}"
    cv2.putText(crop if p.get("present") else t, label, (2, 156),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 255, 0), 1, cv2.LINE_AA)
    out = crop if p.get("present") else t
    return cv2.copyMakeBorder(out, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=(50, 50, 50))


def main():
    out_png = sys.argv[1]
    max_n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    stems = sorted(os.path.splitext(os.path.basename(j))[0]
                   for j in glob.glob(os.path.join(SRC, "*.json")))
    stems = stems[:max_n]
    tiles = [tile_for(s) for s in stems]
    if not tiles:
        print("no sidecars yet")
        return
    cols = 6
    rows = []
    for i in range(0, len(tiles), cols):
        row = tiles[i:i + cols]
        while len(row) < cols:
            row.append(np.zeros_like(tiles[0]))
        rows.append(np.hstack(row))
    cv2.imwrite(out_png, np.vstack(rows))
    print(f"montage: {out_png}  ({len(tiles)} labeled)")


if __name__ == "__main__":
    main()

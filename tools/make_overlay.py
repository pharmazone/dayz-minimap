"""Render a labeling overlay for one minimap so a vision agent can pick the player.

Usage: python tools/make_overlay.py <image_path> <out_dir>
Prints a JSON line with the candidate list; saves <out_dir>/<stem>_overlay.png
showing the full minimap with numbered cyan candidates plus a zoom strip.

Candidates are found with a GENEROUS cyan filter (high recall) so the true player
disc is among them even when it sits next to ring waypoints; the agent decides which
index is the player.
"""
import json
import os
import sys

import cv2
import numpy as np

CYAN_LOWER = (80, 55, 60)      # generous: catch faint/edge markers too
CYAN_UPPER = (108, 255, 255)
MARKER_RATIO = 0.031


def find_candidates(image):
    h, w = image.shape[:2]
    side = min(h, w)
    exp = MARKER_RATIO * side
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(CYAN_LOWER), np.array(CYAN_UPPER))
    # proportional HUD masks (bottom-right zoom hint / watermark)
    mask[int(0.90 * h):, int(0.76 * w):] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    amin = max(12, (0.4 * exp) ** 2)
    amax = (3.5 * exp) ** 2
    smin, smax = 0.4 * exp, 4.0 * exp
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    cands = []
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if not (amin <= a <= amax and smin <= bw <= smax and smin <= bh <= smax):
            continue
        fill = round(a / (bw * bh), 2)
        sat = int(np.mean(hsv[:, :, 1][labels == i]))
        cands.append({"x": int(cents[i][0]), "y": int(cents[i][1]),
                      "w": bw, "h": bh, "area": a, "fill": fill, "sat": sat})
    cands.sort(key=lambda c: (-c["fill"], -c["sat"]))   # solid+saturated first
    return cands, exp


def render(image, cands, exp):
    h, w = image.shape[:2]
    # upscale full view for legibility
    fs = 2 if min(h, w) < 360 else 1
    full = cv2.resize(image, (w * fs, h * fs), interpolation=cv2.INTER_NEAREST) if fs > 1 else image.copy()
    for idx, c in enumerate(cands):
        x, y = c["x"] * fs, c["y"] * fs
        r = int(max(c["w"], c["h"]) * fs * 0.8) + 4
        cv2.rectangle(full, (x - r, y - r), (x + r, y + r), (0, 0, 255), 1)
        cv2.putText(full, str(idx), (x + r + 2, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 255), 1, cv2.LINE_AA)
    # zoom strip: each candidate cropped and magnified
    tiles = []
    half = int(round(exp)) + 6
    for idx, c in enumerate(cands[:12]):
        x, y = c["x"], c["y"]
        crop = image[max(0, y - half):y + half, max(0, x - half):x + half]
        if crop.size == 0:
            continue
        z = cv2.resize(crop, (120, 120), interpolation=cv2.INTER_NEAREST)
        cv2.putText(z, f"{idx} f{c['fill']}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (0, 255, 255), 1, cv2.LINE_AA)
        z = cv2.copyMakeBorder(z, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=(0, 0, 255))
        tiles.append(z)
    strip = np.hstack(tiles) if tiles else None

    fw = full.shape[1]
    if strip is not None:
        if strip.shape[1] < fw:
            strip = cv2.copyMakeBorder(strip, 0, 0, 0, fw - strip.shape[1],
                                       cv2.BORDER_CONSTANT, value=(30, 30, 30))
        else:
            strip = strip[:, :fw]
        sep = np.full((4, fw, 3), 60, np.uint8)
        full = np.vstack([full, sep, strip])
    return full


def main():
    img_path, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    image = cv2.imread(img_path)
    if image is None:
        print(json.dumps({"image": img_path, "error": "unreadable"}))
        return
    h, w = image.shape[:2]
    cands, exp = find_candidates(image)
    stem = os.path.splitext(os.path.basename(img_path))[0]
    out = os.path.join(out_dir, f"{stem}_overlay.png")
    cv2.imwrite(out, render(image, cands, exp))
    print(json.dumps({"image": os.path.basename(img_path), "width": w, "height": h,
                      "expected_marker_px": round(exp, 1), "overlay": out,
                      "candidates": cands}))


if __name__ == "__main__":
    main()

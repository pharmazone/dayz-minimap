"""Detect the DayZ player position marker on a minimap.

The player marker is a solid cyan disc with a lighter directional arrow inside it.
Waypoints are hollow cyan rings with a tail; POI symbols and labels are white. The
marker's pixel size scales with the minimap resolution (~3.1% of the image side), so
candidate sizing is derived from the image dimensions rather than hard-coded.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Cyan band (OpenCV HSV) measured from real markers: hue ~95, S>=~70, V>=~70.
CYAN_LOWER = (85, 70, 70)
CYAN_UPPER = (106, 255, 255)

# Marker diameter as a fraction of the minimap side (measured: 0.0310 @467, 0.0321 @312).
MARKER_RATIO = 0.031

# Minimum confidence to call a candidate the player (else abstain). Synthetic-calibrated;
# recalibrate against the real sources/ set before mass-labeling.
CONFIDENCE_MIN = 0.6


@dataclass
class Candidate:
    x: int
    y: int
    w: int
    h: int
    area: int
    fill: float          # area / bbox area: high => solid disc, low => hollow ring/tail
    saturation: float


@dataclass
class Detection:
    present: bool
    x: int
    y: int
    angle: float | None
    confidence: float
    width: int
    height: int


def expected_marker_px(image) -> float:
    side = min(image.shape[:2])
    return MARKER_RATIO * side


def find_candidates(image) -> list[Candidate]:
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(CYAN_LOWER), np.array(CYAN_UPPER))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    exp = expected_marker_px(image)
    amin, amax = (0.4 * exp) ** 2, (2.5 * exp) ** 2
    smin, smax = 0.5 * exp, 3.0 * exp

    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    out: list[Candidate] = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if not (amin <= area <= amax and smin <= bw <= smax and smin <= bh <= smax):
            continue
        fill = area / (bw * bh)
        sat = float(np.mean(hsv[:, :, 1][labels == i]))
        out.append(Candidate(int(cents[i][0]), int(cents[i][1]), bw, bh, area, fill, sat))
    return out


def player_score(cand: Candidate, exp: float) -> float:
    """Higher for a solid, saturated, correctly-sized disc; lower for hollow
    ring+tail waypoints (low fill) and off-size blobs. Range ~0..4."""
    longest = max(cand.w, cand.h)
    size_fit = np.exp(-((longest - exp) ** 2) / (2 * (0.5 * exp) ** 2))
    return 2.0 * cand.fill + cand.saturation / 255.0 + size_fit


def _confidence(score: float) -> float:
    return float(min(score / 4.0, 1.0))


def detect_player(image) -> Detection | None:
    h, w = image.shape[:2]
    candidates = find_candidates(image)
    if not candidates:
        return None
    exp = expected_marker_px(image)
    best = max(candidates, key=lambda c: player_score(c, exp))
    conf = _confidence(player_score(best, exp))
    if conf < CONFIDENCE_MIN:
        return None
    return Detection(True, best.x, best.y, None, round(conf, 3), w, h)

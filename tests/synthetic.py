"""Synthetic DayZ-style minimaps with known ground truth, for detector tests.

The real player marker is a solid cyan disc with a lighter directional arrow inside
it. Waypoints are hollow cyan rings with a tail. POI symbols and place labels are
white (not cyan). These helpers reproduce that structure at the real ~12-16px scale
so detector logic can be tested against known answers.
"""
import cv2
import numpy as np


def _hsv_to_bgr(h, s, v):
    px = np.uint8([[[h, s, v]]])
    return tuple(int(c) for c in cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0, 0])


CYAN_DISC = _hsv_to_bgr(95, 180, 160)   # solid player body
CYAN_ARROW = _hsv_to_bgr(95, 70, 245)   # lighter arrow inside the disc
CYAN_RING = _hsv_to_bgr(95, 190, 175)   # waypoint ring + tail
WHITE = (240, 240, 240)


def blank_minimap(h=467, w=467, seed=0):
    """Gray terrain background with mild noise (no markers)."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 110, np.uint8)
    noise = rng.integers(-12, 13, (h, w, 3), dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def draw_player(img, center, angle_deg, radius=7):
    """Solid cyan disc with a lighter arrow pointing at angle_deg (CV image angle:
    0 = +x/right, increasing clockwise because y points down)."""
    cx, cy = center
    cv2.circle(img, (cx, cy), radius, CYAN_DISC, -1, cv2.LINE_AA)
    a = np.deg2rad(angle_deg)
    tip = (int(round(cx + np.cos(a) * radius)), int(round(cy + np.sin(a) * radius)))
    bl = (int(round(cx + np.cos(a + 2.4) * radius * 0.7)),
          int(round(cy + np.sin(a + 2.4) * radius * 0.7)))
    br = (int(round(cx + np.cos(a - 2.4) * radius * 0.7)),
          int(round(cy + np.sin(a - 2.4) * radius * 0.7)))
    cv2.fillConvexPoly(img, np.array([tip, bl, br]), CYAN_ARROW, cv2.LINE_AA)
    return img


def draw_waypoint(img, center, tail_angle_deg=30, radius=6):
    """Hollow cyan ring with a tail/leader-line (the dominant decoy)."""
    cx, cy = center
    cv2.circle(img, (cx, cy), radius, CYAN_RING, 2, cv2.LINE_AA)
    a = np.deg2rad(tail_angle_deg)
    end = (int(round(cx + np.cos(a) * radius * 3)),
           int(round(cy + np.sin(a) * radius * 3)))
    cv2.line(img, (cx, cy), end, CYAN_RING, 2, cv2.LINE_AA)
    return img


def draw_poi(img, center, size=8):
    """White diamond-with-bar landmark symbol (not cyan)."""
    cx, cy = center
    pts = np.array([(cx, cy - size), (cx + size, cy), (cx, cy + size), (cx - size, cy)])
    cv2.polylines(img, [pts], True, WHITE, 1, cv2.LINE_AA)
    cv2.line(img, (cx, cy - size // 2), (cx, cy + size // 2), (45, 45, 45), 2)
    return img


def draw_text(img, origin, text="Lobel"):
    """White place label (not cyan)."""
    cv2.putText(img, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
    return img

"""Tests for the rotation data-augmentation tool: the label transform must match
cv2.rotate pixel-for-pixel, and the rewritten sidecars must keep the compass-bearing
angle convention (0 = North, clockwise) and all untouched metadata.
"""
import json

import cv2
import numpy as np
import pytest

import rotate_augment as ra
from synthetic import blank_minimap, draw_player

ROTS = (90, 180, 270)


# ------------------------------------------------------------- point transform
@pytest.mark.parametrize("rot", ROTS)
def test_rotate_point_matches_cv2_rotate_pixels(rot):
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, (17, 31, 3), dtype=np.uint8)   # non-square: w=31, h=17
    h, w = img.shape[:2]
    rotated = cv2.rotate(img, ra.CV2_ROTATE[rot])

    corners = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]
    randoms = list(zip(rng.integers(0, w, 25).tolist(), rng.integers(0, h, 25).tolist()))
    for x, y in corners + randoms:
        nx, ny = ra.rotate_point(x, y, w, h, rot)
        assert tuple(rotated[ny, nx]) == tuple(img[y, x]), (rot, x, y)


def test_rotate_point_rejects_bad_rotation():
    with pytest.raises(ValueError):
        ra.rotate_point(0, 0, 10, 10, 45)


# ------------------------------------------------------------------ angle math
def test_bearing_adds_rotation_and_wraps():
    assert ra.rotate_bearing(350, 90) == 80
    assert ra.rotate_bearing(143, 180) == 323
    assert ra.rotate_bearing(92, 270) == 2


@pytest.mark.parametrize("rot", ROTS)
@pytest.mark.parametrize("angle", [0, 90.5, 143.0, 359.9])
def test_bearing_stays_in_0_360(angle, rot):
    assert 0 <= ra.rotate_bearing(angle, rot) < 360


# ------------------------------------------------------------------ end to end
# Hand-computed for (x=200, y=90) on a 320x240 image, clockwise rotations.
EXPECTED_XY = {90: (149, 200), 180: (119, 149), 270: (90, 119)}


def test_end_to_end_writes_three_rotated_pairs(tmp_path):
    img = blank_minimap(h=240, w=320, seed=3)        # non-square
    draw_player(img, (200, 90), angle_deg=30)        # real ~14px marker scale
    cv2.imwrite(str(tmp_path / "demo.png"), img)
    (tmp_path / "demo.json").write_text(json.dumps({
        "image": "demo.png", "width": 320, "height": 240, "marker_px": 9.9,
        "player": {"present": True, "x": 200, "y": 90,
                   "angle_deg": 143.0, "confidence": 0.85},
        "source": "human", "needs_review": False, "note": "synthetic fixture"}))
    out = tmp_path / "rotated"

    ra.main([str(tmp_path / "demo.png"), "--out", str(out)])

    assert sorted(p.name for p in out.iterdir()) == sorted(
        f"{rot}-demo.{ext}" for rot in ROTS for ext in ("png", "json"))
    for rot in ROTS:
        data = json.loads((out / f"{rot}-demo.json").read_text())
        assert data["image"] == f"{rot}-demo.png"
        assert data["source_image"] == "demo.png"
        assert data["rotation_deg"] == rot
        expected_size = (240, 320) if rot in (90, 270) else (320, 240)
        assert (data["width"], data["height"]) == expected_size
        ex, ey = EXPECTED_XY[rot]
        assert (data["player"]["x"], data["player"]["y"]) == (ex, ey)
        assert data["player"]["angle_deg"] == (143.0 + rot) % 360
        # untouched metadata survives the copy
        assert data["marker_px"] == 9.9
        assert data["player"]["confidence"] == 0.85
        assert data["source"] == "human"
        assert data["needs_review"] is False
        assert data["note"] == "synthetic fixture"
        # the player pixel really moved where the label says it did
        rimg = cv2.imread(str(out / f"{rot}-demo.png"))
        assert tuple(rimg[ey, ex]) == tuple(img[90, 200])


def test_absent_player_keeps_nulls(tmp_path):
    cv2.imwrite(str(tmp_path / "empty.png"), blank_minimap(h=100, w=160, seed=1))
    (tmp_path / "empty.json").write_text(json.dumps({
        "image": "empty.png", "width": 160, "height": 100, "marker_px": 3.1,
        "player": {"present": False, "x": None, "y": None,
                   "angle_deg": None, "confidence": 0.0},
        "source": "absent", "needs_review": False, "note": ""}))
    out = tmp_path / "rotated"

    ra.main([str(tmp_path / "empty.png"), "--out", str(out)])

    for rot in ROTS:
        assert (out / f"{rot}-empty.png").exists()
        data = json.loads((out / f"{rot}-empty.json").read_text())
        assert data["player"] == {"present": False, "x": None, "y": None,
                                  "angle_deg": None, "confidence": 0.0}
        assert data["rotation_deg"] == rot


def test_missing_sidecar_exits_naming_the_file(tmp_path, capsys):
    cv2.imwrite(str(tmp_path / "orphan.png"), blank_minimap(h=50, w=60))
    cv2.imwrite(str(tmp_path / "good.png"), blank_minimap(h=50, w=60))
    (tmp_path / "good.json").write_text(json.dumps(
        {"image": "good.png", "width": 60, "height": 50,
         "player": {"present": False, "x": None, "y": None,
                    "angle_deg": None, "confidence": 0.0}}))
    out = tmp_path / "rotated"

    with pytest.raises(SystemExit):
        ra.main([str(tmp_path / "orphan.png"), str(tmp_path / "good.png"),
                 "--out", str(out)])

    # the bad file is named on stderr, and the batch continues past it
    assert "orphan.json" in capsys.readouterr().err
    for rot in ROTS:
        assert (out / f"{rot}-good.png").exists()

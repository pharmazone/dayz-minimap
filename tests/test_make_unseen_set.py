"""Tests for the 45-degree unseen-set generator: clockwise rotation on the same
canvas with the original image's pixels pasted into the uncovered corner wedges,
matrix-based label transform (bearing gains 45), and skip rules that drop samples
whose rotated label would be unreliable."""
import json
import math
from pathlib import Path

import cv2
import numpy as np

import make_unseen_set as mus

S45 = math.sqrt(0.5)


def _expected_point(x, y, w, h):
    """Manual 45-degree clockwise rotation about the canvas center (y points down)."""
    cx, cy = (w - 1) / 2, (h - 1) / 2
    dx, dy = x - cx, y - cy
    return cx + dx * S45 - dy * S45, cy + dx * S45 + dy * S45


# ---------------------------------------------------------------- rotation math
def test_point_transform_matches_manual_45_clockwise():
    M = mus.rotation_matrix(100, 100)
    for x, y in [(60.0, 45.0), (10.0, 80.0), (49.5, 49.5), (95.0, 50.0)]:
        ex, ey = _expected_point(x, y, 100, 100)
        nx, ny = mus.transform_point(M, x, y)
        assert abs(nx - ex) < 0.6 and abs(ny - ey) < 0.6, (x, y)


def test_rotation_is_clockwise_pixelwise():
    img = np.full((101, 101, 3), 60, np.uint8)
    img[18:23, 48:53] = (0, 0, 255)               # red block centered at (50, 20)
    out, _ = mus.rotate_with_corner_fill(img, mus.rotation_matrix(101, 101))
    ex, ey = _expected_point(50, 20, 101, 101)    # clockwise -> upper-right
    assert out[round(ey), round(ex), 2] > 200
    assert out[round(ey), 100 - round(ex), 2] < 100   # mirrored (ccw) spot stays bg


def test_corner_wedges_keep_original_pixels_and_nothing_black():
    img = np.full((100, 100, 3), 60, np.uint8)
    img[:8, :8] = (200, 10, 10)
    img[:8, -8:] = (10, 200, 10)
    img[-8:, :8] = (10, 10, 200)
    img[-8:, -8:] = (200, 200, 10)
    out, mask = mus.rotate_with_corner_fill(img, mus.rotation_matrix(100, 100))
    for y, x in [(0, 0), (0, 99), (99, 0), (99, 99)]:
        assert mask[y, x] < 128
        assert tuple(out[y, x]) == tuple(img[y, x]), (y, x)
    assert not np.any(np.all(out == 0, axis=2))   # no unfilled black pixels anywhere


# ------------------------------------------------------------------- skip rules
def _geometry(w=100, h=100, marker_px=14):
    M = mus.rotation_matrix(w, h)
    _, mask = mus.rotate_with_corner_fill(np.full((h, w, 3), 60, np.uint8), M)
    return M, mus.erode_mask(mask, marker_px)


def test_skip_when_rotated_marker_not_fully_in_coverage():
    M, eroded = _geometry()
    assert mus.safe_label(M, eroded, 95, 50) is None   # lands in eroded boundary band
    assert mus.safe_label(M, eroded, 5, 5) is None     # lands off-canvas


def test_skip_when_original_marker_in_pasted_corner():
    M, eroded = _geometry()
    nx, ny = mus.transform_point(M, 17, 17)
    assert eroded[round(ny), round(nx)] >= 128         # rule (a) alone would keep it
    assert mus.safe_label(M, eroded, 17, 17) is None   # rule (b) skips it


def test_safe_label_keeps_central_marker():
    M, eroded = _geometry()
    nx, ny = mus.safe_label(M, eroded, 60, 45)
    ex, ey = _expected_point(60, 45, 100, 100)
    assert abs(nx - ex) < 0.6 and abs(ny - ey) < 0.6


# ------------------------------------------------------------------ end to end
def _write_sample(d, name, x, y, angle=330.0, size=100, present=True):
    img = np.full((size, size, 3), 60, np.uint8)
    if present:
        cv2.circle(img, (x, y), 5, (255, 255, 0), -1)
    cv2.imwrite(str(d / f"{name}.png"), img)
    player = ({"present": True, "x": x, "y": y, "angle_deg": angle, "confidence": 0.85}
              if present else
              {"present": False, "x": None, "y": None, "angle_deg": None, "confidence": 0.0})
    (d / f"{name}.json").write_text(json.dumps({
        "image": f"{name}.png", "width": size, "height": size, "marker_px": 14,
        "player": player, "source": "human", "needs_review": False, "note": "fixture"}))


def test_main_writes_valid_sidecars_and_skips_unreliable(tmp_path, capsys):
    data = tmp_path / "data"
    data.mkdir()
    _write_sample(data, "demo_1", 60, 45)        # good
    _write_sample(data, "demo_2", 95, 50)        # rotated marker leaves coverage
    _write_sample(data, "demo_3", 17, 17)        # original marker in pasted corner
    _write_sample(data, "demo_4", 0, 0, present=False)   # absent player: ignored
    _write_sample(data, "90-demo_1", 45, 60)     # rotated copy: not an original
    out = tmp_path / "unseen"

    mus.main(["--n", "10", "--data", str(data), "--out", str(out), "--seed", "1"])

    assert sorted(p.name for p in out.iterdir()) == ["45-demo_1.json", "45-demo_1.png"]
    summary = capsys.readouterr().out
    assert "written 1" in summary and "skipped 2" in summary

    side = json.loads((out / "45-demo_1.json").read_text())
    ex, ey = _expected_point(60, 45, 100, 100)
    assert side["image"] == "45-demo_1.png"
    assert (side["width"], side["height"]) == (100, 100)
    assert side["marker_px"] == 14
    assert side["source"] == "derived"
    assert side["needs_review"] is False
    assert side["source_image"] == "demo_1.png"
    assert side["rotation_deg"] == 45
    p = side["player"]
    assert p["present"] is True
    assert abs(p["x"] - ex) < 0.6 and abs(p["y"] - ey) < 0.6
    assert p["angle_deg"] == (330.0 + 45) % 360   # bearing gains the rotation, wraps
    assert p["confidence"] == 0.85

    rimg = cv2.imread(str(out / "45-demo_1.png"))
    b, g, r = rimg[round(ey), round(ex)]          # the cyan disc really moved there
    assert b > 200 and g > 200 and r < 100
    assert tuple(rimg[0, 0]) == (60, 60, 60)      # corner wedge pasted from original


def test_main_uses_only_val_split_originals(tmp_path):
    from training.dataset import load_samples, split_samples
    data = tmp_path / "data"
    data.mkdir()
    for name in ["aaa_1", "aaa_2", "bbb_1", "bbb_2"]:
        _write_sample(data, name, 60, 45)
    out = tmp_path / "unseen"

    mus.main(["--n", "10", "--data", str(data), "--out", str(out)])

    _, val = split_samples(load_samples(data))
    expected = sorted(f"45-{Path(s.path).stem}.png" for s in val)
    assert len(expected) == 2                     # the split really held a session out
    assert sorted(p.name for p in out.glob("*.png")) == expected


def test_n_limits_sample_count(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for i in range(1, 4):
        _write_sample(data, f"demo_{i}", 60, 45)
    out = tmp_path / "unseen"

    mus.main(["--n", "2", "--data", str(data), "--out", str(out), "--seed", "3"])

    assert len(list(out.glob("*.png"))) == 2

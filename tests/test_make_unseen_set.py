"""Tests for the unseen-set generator: clockwise rotation by an arbitrary angle on
the same canvas with the original image's pixels pasted into the uncovered corner
wedges, matrix-based label transform (bearing gains the angle), and skip rules that
drop samples whose rotated label would be unreliable."""
import json
import math
from pathlib import Path

import cv2
import numpy as np

import make_unseen_set as mus


def _expected_point(x, y, w, h, angle=45.0):
    """Manual `angle`-degree clockwise rotation about the canvas center (y points down)."""
    cx, cy = (w - 1) / 2, (h - 1) / 2
    dx, dy = x - cx, y - cy
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return cx + dx * c - dy * s, cy + dx * s + dy * c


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


# ------------------------------------------------------------- arbitrary angles
def test_point_transform_matches_manual_30_clockwise():
    M = mus.rotation_matrix(100, 100, 30.0)
    for x, y in [(60.0, 45.0), (10.0, 80.0), (49.5, 49.5), (75.0, 30.0)]:
        ex, ey = _expected_point(x, y, 100, 100, 30.0)
        nx, ny = mus.transform_point(M, x, y)
        assert abs(nx - ex) < 0.6 and abs(ny - ey) < 0.6, (x, y)


def test_rotation_30_is_clockwise_pixelwise():
    img = np.full((101, 101, 3), 60, np.uint8)
    img[18:23, 48:53] = (0, 0, 255)               # red block centered at (50, 20)
    out, _ = mus.rotate_with_corner_fill(img, mus.rotation_matrix(101, 101, 30.0))
    ex, ey = _expected_point(50, 20, 101, 101, 30.0)
    assert out[round(ey), round(ex), 2] > 200
    assert out[round(ey), 100 - round(ex), 2] < 100   # mirrored (ccw) spot stays bg


def test_random_angle_bounds_and_90_multiple_exclusion():
    for i in range(300):
        a = mus.random_angle(7, i)
        assert 5.0 <= a <= 355.0
        assert min(a % 90.0, 90.0 - a % 90.0) >= 5.0, a


def test_random_angle_deterministic_per_seed_and_index():
    assert mus.random_angle(7, 3) == mus.random_angle(7, 3)
    assert mus.random_angle(7, 3) != mus.random_angle(7, 4)
    assert mus.random_angle(8, 3) != mus.random_angle(7, 3)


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


def test_n_zero_selects_all_eligible(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for i in range(1, 4):
        _write_sample(data, f"demo_{i}", 60, 45)
    out = tmp_path / "unseen"

    mus.main(["--n", "0", "--data", str(data), "--out", str(out)])

    assert len(list(out.glob("*.png"))) == 3


def test_main_angle_30_label_math_naming_and_bearing_wrap(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _write_sample(data, "demo_1", 60, 45, angle=340.0)
    out = tmp_path / "unseen"

    mus.main(["--n", "0", "--data", str(data), "--out", str(out), "--angle", "30"])

    side = json.loads((out / "30-demo_1.json").read_text())
    assert side["rotation_deg"] == 30.0
    ex, ey = _expected_point(60, 45, 100, 100, 30.0)
    p = side["player"]
    assert abs(p["x"] - ex) < 0.6 and abs(p["y"] - ey) < 0.6
    assert p["angle_deg"] == (340.0 + 30.0) % 360   # wraps past North -> 10
    rimg = cv2.imread(str(out / "30-demo_1.png"))
    b, g, r = rimg[round(ey), round(ex)]            # the cyan disc really moved there
    assert b > 200 and g > 200 and r < 100


def test_sidecar_carries_exact_float_rotation_and_split(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _write_sample(data, "demo_1", 60, 45)
    out = tmp_path / "unseen"

    mus.main(["--n", "0", "--data", str(data), "--out", str(out), "--angle", "33.3"])

    side = json.loads((out / "33-demo_1.json").read_text())   # name uses int(round())
    assert side["rotation_deg"] == 33.3
    assert side["split"] == "val"


def test_splits_all_covers_both_sides_and_tags_split(tmp_path):
    from training.dataset import load_samples, split_samples
    data = tmp_path / "data"
    data.mkdir()
    for name in ["aaa_1", "aaa_2", "bbb_1", "bbb_2"]:
        _write_sample(data, name, 60, 45)
    out = tmp_path / "unseen"

    mus.main(["--n", "0", "--data", str(data), "--out", str(out), "--splits", "all"])

    assert len(list(out.glob("*.png"))) == 4
    _, val = split_samples(load_samples(data))
    val_names = {Path(s.path).name for s in val}
    splits_seen = set()
    for j in sorted(out.glob("*.json")):
        side = json.loads(j.read_text())
        expected = "val" if side["source_image"] in val_names else "train"
        assert side["split"] == expected
        splits_seen.add(side["split"])
    assert splits_seen == {"train", "val"}


def _write_absent(d, name, size=100, confidence=0.0, corner=None):
    img = np.full((size, size, 3), 60, np.uint8)
    if corner is not None:
        img[:8, :8] = corner
    cv2.imwrite(str(d / f"{name}.png"), img)
    (d / f"{name}.json").write_text(json.dumps({
        "image": f"{name}.png", "width": size, "height": size, "marker_px": 14,
        "player": {"present": False, "x": None, "y": None, "angle_deg": None,
                   "confidence": confidence},
        "source": "human", "needs_review": False, "note": "fixture"}))


# ------------------------------------------------------------------ absent mode
def test_absent_only_selects_only_absent_originals(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _write_sample(data, "pres_1", 60, 45)              # present: excluded
    _write_absent(data, "abs_1")
    _write_absent(data, "abs_2")
    _write_absent(data, "90-abs_1")                    # rotated copy: not an original
    out = tmp_path / "unseen"

    mus.main(["--n", "0", "--data", str(data), "--out", str(out),
              "--absent-only", "--splits", "all"])

    assert sorted(p.name for p in out.glob("*.png")) == ["45-abs_1.png", "45-abs_2.png"]


def test_absent_sidecar_null_label_copied_confidence_and_meta(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _write_absent(data, "abs_1", confidence=0.3)
    out = tmp_path / "unseen"

    mus.main(["--n", "0", "--data", str(data), "--out", str(out),
              "--absent-only", "--splits", "all", "--angle", "33.3"])

    side = json.loads((out / "33-abs_1.json").read_text())
    assert side["image"] == "33-abs_1.png"
    assert side["source"] == "derived"
    assert side["source_image"] == "abs_1.png"
    assert side["rotation_deg"] == 33.3
    assert side["split"] == "val"
    assert side["player"] == {"present": False, "x": None, "y": None,
                              "angle_deg": None, "confidence": 0.3}


def test_absent_mode_never_invokes_skip_rules_and_backfills_corners(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    _write_absent(data, "abs_1", corner=(200, 10, 10))   # cyan-free corner content
    out = tmp_path / "unseen"

    def boom(*a, **k):
        raise AssertionError("skip rules must not run in absent mode")
    monkeypatch.setattr(mus, "safe_label", boom)

    mus.main(["--n", "0", "--data", str(data), "--out", str(out),
              "--absent-only", "--splits", "all"])

    rimg = cv2.imread(str(out / "45-abs_1.png"))
    assert tuple(rimg[0, 0]) == (200, 10, 10)            # corner wedge from original


def test_absent_mode_respects_val_split_default(tmp_path):
    from training.dataset import load_samples, split_samples
    data = tmp_path / "data"
    data.mkdir()
    for name in ["aaa_1", "aaa_2", "bbb_1", "bbb_2"]:
        _write_absent(data, name)
    out = tmp_path / "unseen"

    mus.main(["--n", "0", "--data", str(data), "--out", str(out), "--absent-only"])

    _, val = split_samples(load_samples(data))
    expected = sorted(f"45-{Path(s.path).stem}.png" for s in val)
    assert len(expected) == 2                     # the split really held a session out
    assert sorted(p.name for p in out.glob("*.png")) == expected


# ----------------------------------------------------------------------- copies
def test_copies_random_distinct_deterministic_angles_and_names(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _write_sample(data, "demo_1", 60, 45)
    out1, out2 = tmp_path / "u1", tmp_path / "u2"

    for out in (out1, out2):
        mus.main(["--n", "0", "--data", str(data), "--out", str(out),
                  "--angle", "random", "--copies", "3", "--seed", "9"])

    names = sorted(p.name for p in out1.glob("*.json"))
    assert len(names) == 3
    assert names == sorted(p.name for p in out2.glob("*.json"))
    angles = set()
    for name in names:
        side = json.loads((out1 / name).read_text())
        a = side["rotation_deg"]
        angles.add(a)
        copy = int(name.split("-")[1][1:])        # "<deg>-c<copy>-demo_1.json"
        assert name == f"{int(round(a))}-c{copy}-demo_1.json"
        assert a == mus.random_angle(9, 0, copy)  # seeded f"{seed}:{index}:{copy}"
        assert side == json.loads((out2 / name).read_text())
    assert len(angles) == 3


def test_copies_with_absent_mode_collision_free_names(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _write_absent(data, "abs_1")
    out = tmp_path / "unseen"

    mus.main(["--n", "0", "--data", str(data), "--out", str(out),
              "--absent-only", "--splits", "all", "--copies", "2"])

    assert sorted(p.name for p in out.glob("*.png")) == \
        ["45-c0-abs_1.png", "45-c1-abs_1.png"]


def test_copies_one_keeps_legacy_naming_and_random_seeding(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _write_sample(data, "demo_1", 60, 45)
    out = tmp_path / "unseen"

    mus.main(["--n", "0", "--data", str(data), "--out", str(out),
              "--angle", "random", "--seed", "9"])

    names = [p.name for p in out.glob("*.json")]
    a = mus.random_angle(9, 0)                    # legacy f"{seed}:{index}" key
    assert names == [f"{int(round(a))}-demo_1.json"]
    assert json.loads((out / names[0]).read_text())["rotation_deg"] == a


def test_random_angles_deterministic_and_named_by_rounded_angle(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for i in range(1, 4):
        _write_sample(data, f"demo_{i}", 60, 45)
    out1, out2 = tmp_path / "u1", tmp_path / "u2"

    for out in (out1, out2):
        mus.main(["--n", "0", "--data", str(data), "--out", str(out),
                  "--angle", "random", "--seed", "9"])

    names = sorted(p.name for p in out1.glob("*.json"))
    assert names and names == sorted(p.name for p in out2.glob("*.json"))
    for name in names:
        side = json.loads((out1 / name).read_text())
        a = side["rotation_deg"]
        assert isinstance(a, float)
        assert 5.0 <= a <= 355.0 and min(a % 90.0, 90.0 - a % 90.0) >= 5.0
        assert name.startswith(f"{int(round(a))}-")
        assert side == json.loads((out2 / name).read_text())

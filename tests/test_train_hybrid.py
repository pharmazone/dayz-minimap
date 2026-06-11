"""Unit tests for training.train_hybrid pure helpers and evaluate routing — CPU, no dataset/."""

import math
import random

import cv2
import pytest
import torch
from synthetic import blank_minimap, draw_player

from training import evaluate, train_hybrid
from training.dataset import Sample, bearing_to_sincos


def _sample(present=True, x=200.0, y=150.0, bearing=90.0, w=400, h=300, path="img.png"):
    return Sample(
        path=path,
        width=w,
        height=h,
        present=present,
        x=x if present else None,
        y=y if present else None,
        bearing_deg=bearing if present else None,
    )


# --- CLI ---


def test_parse_args_defaults():
    args = train_hybrid.parse_args([])
    assert args.data == "dataset"
    assert args.epochs == 15
    assert args.batch_size == 256
    assert args.lr == 1e-3
    assert args.out == "training/runs/hybrid"
    assert args.device == "cpu"
    assert args.seed == 0
    assert args.patience == 4
    assert args.limit == 0


# --- crop planning (stubbed proposals, no images, no CropNet) ---


def test_plan_crops_present_counts_and_targets():
    s = _sample(bearing=90.0)
    marker_px = 14.0
    far = [(50.0, 50.0), (350.0, 250.0), (300.0, 40.0), (60.0, 260.0), (10.0, 10.0), (390.0, 10.0)]
    near = [(s.x + 5.0, s.y), (s.x, s.y - 10.0)]  # inside 1.5*marker_px = 21px
    specs = train_hybrid.plan_crops(s, near + far, marker_px, random.Random(0))
    assert len(specs) == 7  # 2 positives + 4 proposal negatives + 1 random background
    pos = [c for c in specs if c.is_player == 1.0]
    neg = [c for c in specs if c.is_player == 0.0]
    assert len(pos) == 2 and len(neg) == 5
    sc = bearing_to_sincos(90.0)
    for c in pos:
        assert c.sincos == pytest.approx(sc)
    for c in neg:
        assert c.sincos == (0.0, 0.0)


def test_plan_crops_positive_jitter_within_two_px():
    s = _sample()
    rng = random.Random(1)
    offsets = []
    for _ in range(40):
        for c in train_hybrid.plan_crops(s, [], 14.0, rng)[:2]:
            offsets.append((c.cx - s.x, c.cy - s.y))
    assert all(abs(dx) <= 2.0 and abs(dy) <= 2.0 for dx, dy in offsets)
    assert max(abs(dx) for dx, _ in offsets) > 0.5  # jitter actually applied


def test_plan_crops_excludes_proposals_near_label():
    s = _sample()
    marker_px = 14.0
    near = [(s.x + 10.0, s.y), (s.x, s.y + 20.0)]  # < 21px from the label
    far = [(s.x + 30.0, s.y)]
    specs = train_hybrid.plan_crops(s, near + far, marker_px, random.Random(0))
    neg_centers = [(c.cx, c.cy) for c in specs if c.is_player == 0.0]
    for p in near:
        assert p not in neg_centers
    assert far[0] in neg_centers


def test_plan_crops_caps_proposal_negatives_at_four():
    s = _sample()
    far = [(10.0 * i + 5.0, 10.0) for i in range(9)]
    specs = train_hybrid.plan_crops(s, far, 14.0, random.Random(0))
    assert len(specs) == 2 + 4 + 1


def test_plan_crops_skips_positives_when_bearing_none():
    s = _sample()
    s.bearing_deg = None
    specs = train_hybrid.plan_crops(s, [(50.0, 50.0)], 14.0, random.Random(0))
    assert all(c.is_player == 0.0 for c in specs)


def test_plan_crops_absent_sample_uses_all_proposals_only():
    s = _sample(present=False)
    proposals = [(10.0, 10.0), (50.0, 70.0), (300.0, 200.0)]
    specs = train_hybrid.plan_crops(s, proposals, 14.0, random.Random(0))
    assert [(c.cx, c.cy) for c in specs] == proposals
    assert all(c.is_player == 0.0 and c.sincos == (0.0, 0.0) for c in specs)


def test_plan_crops_random_background_in_bounds_and_off_label():
    s = _sample()
    marker_px = 14.0
    for seed in range(20):
        bg = train_hybrid.plan_crops(s, [], marker_px, random.Random(seed))[-1]
        assert bg.is_player == 0.0
        assert 0.0 <= bg.cx <= s.width - 1 and 0.0 <= bg.cy <= s.height - 1
        assert math.hypot(bg.cx - s.x, bg.cy - s.y) > 1.5 * marker_px


def test_plan_crops_deterministic_for_same_seed():
    s = _sample()
    proposals = [(50.0, 50.0), (300.0, 250.0)]
    a = train_hybrid.plan_crops(s, proposals, 14.0, random.Random(7))
    b = train_hybrid.plan_crops(s, proposals, 14.0, random.Random(7))
    assert a == b


# --- record building from stubbed detections ---


def test_build_record_present_hit():
    s = _sample(x=100.0, y=100.0, bearing=10.0)
    det = {"x": 103.0, "y": 104.0, "bearing_deg": 350.0, "confidence": 0.8}
    rec = train_hybrid.build_record(s, det)
    assert rec["gt_present"] and rec["pred_present"]
    assert rec["confidence"] == 0.8
    assert rec["pos_err"] == pytest.approx(5.0)
    assert rec["ang_err"] == pytest.approx(20.0)


def test_build_record_present_abstain():
    rec = train_hybrid.build_record(_sample(), None)
    assert rec == {
        "gt_present": True,
        "pred_present": False,
        "confidence": 0.0,
        "pos_err": None,
        "ang_err": None,
    }


def test_build_record_absent_false_positive():
    det = {"x": 5.0, "y": 5.0, "bearing_deg": 0.0, "confidence": 0.6}
    rec = train_hybrid.build_record(_sample(present=False), det)
    assert not rec["gt_present"] and rec["pred_present"]
    assert rec["pos_err"] is None and rec["ang_err"] is None


def test_build_record_bearing_none_skips_angle():
    s = _sample()
    s.bearing_deg = None
    det = {"x": s.x, "y": s.y, "bearing_deg": 90.0, "confidence": 0.9}
    rec = train_hybrid.build_record(s, det)
    assert rec["pos_err"] == 0.0
    assert rec["ang_err"] is None


def test_collect_hybrid_records_runs_detect_per_image(tmp_path):
    img = blank_minimap()
    draw_player(img, (233, 200), 45.0)
    p1, p2 = tmp_path / "a_1.png", tmp_path / "b_1.png"
    cv2.imwrite(str(p1), img)
    cv2.imwrite(str(p2), blank_minimap(seed=1))
    samples = [
        Sample(str(p1), 467, 467, True, 233.0, 200.0, 45.0),
        Sample(str(p2), 467, 467, False, None, None, None),
    ]
    dets = iter([{"x": 230.0, "y": 204.0, "bearing_deg": 50.0, "confidence": 0.8}, None])
    shapes = []

    def detect_fn(image, model, thr, device="cpu"):
        shapes.append(image.shape)
        return next(dets)

    records = train_hybrid.collect_hybrid_records(samples, None, 0.0, detect_fn=detect_fn)
    assert shapes == [(467, 467, 3)] * 2
    assert records[0]["pred_present"] and records[0]["confidence"] == 0.8
    assert records[0]["pos_err"] == pytest.approx(5.0)
    assert records[0]["ang_err"] == pytest.approx(5.0)
    assert records[1] == {
        "gt_present": False,
        "pred_present": False,
        "confidence": 0.0,
        "pos_err": None,
        "ang_err": None,
    }


# --- early stop on presence F1 ---


def test_presence_f1():
    records = [
        {"gt_present": True, "pred_present": True},
        {"gt_present": True, "pred_present": True},
        {"gt_present": True, "pred_present": False},
        {"gt_present": False, "pred_present": True},
        {"gt_present": False, "pred_present": False},
    ]
    assert train_hybrid.presence_f1(records) == pytest.approx(4 / 6)
    assert train_hybrid.presence_f1([]) == 0.0


def test_should_stop_f1_stops_when_best_is_patience_old():
    assert not train_hybrid.should_stop_f1([], 3)
    assert not train_hybrid.should_stop_f1([0.2, 0.5, 0.9], 3)  # still improving
    assert not train_hybrid.should_stop_f1([0.9, 0.5, 0.4], 3)  # only 2 since best
    assert train_hybrid.should_stop_f1([0.9, 0.5, 0.4, 0.3], 3)
    assert train_hybrid.should_stop_f1([0.5, 0.5, 0.5, 0.5], 3)  # plateau, ties keep first


# --- checkpoint shape ---


def test_make_checkpoint_shape():
    sd = {"w": torch.zeros(1)}
    ckpt = train_hybrid.make_checkpoint(sd, 0.31)
    assert set(ckpt) == {"state_dict", "model", "input_size", "conf_threshold"}
    assert ckpt["model"] == "hybrid"
    assert ckpt["input_size"] == 32
    assert ckpt["conf_threshold"] == 0.31
    assert ckpt["state_dict"] is sd


# --- evaluate.py routing ---


def test_eval_pipeline_routes_by_model_name():
    assert evaluate.eval_pipeline("hybrid") == "hybrid"
    assert evaluate.eval_pipeline("heatmap") == "decode"
    assert evaluate.eval_pipeline("regression") == "decode"


def test_evaluate_hybrid_checkpoint_uses_full_image_pipeline(tmp_path, monkeypatch):
    ckpt_path = tmp_path / "hybrid.pt"
    torch.save(
        {"state_dict": {}, "model": "hybrid", "input_size": 32, "conf_threshold": 0.25},
        ckpt_path,
    )
    canned = [
        {"gt_present": True, "pred_present": True, "confidence": 0.9, "pos_err": 3.0, "ang_err": 5.0},
        {"gt_present": False, "pred_present": False, "confidence": 0.1, "pos_err": None, "ang_err": None},
    ]
    seen = {}

    def fake_hybrid_records(ckpt, val_samples, device):
        seen["model"] = ckpt["model"]
        seen["thr"] = ckpt["conf_threshold"]
        return [dict(r) for r in canned]

    monkeypatch.setattr(evaluate, "hybrid_records", fake_hybrid_records)
    monkeypatch.setattr(evaluate.dataset, "load_samples", lambda d: [])
    monkeypatch.setattr(evaluate.dataset, "split_samples", lambda s: ([], []))
    monkeypatch.chdir(tmp_path)

    evaluate.main(["--data", "unused", "--checkpoints", str(ckpt_path), "--device", "cpu"])

    assert seen == {"model": "hybrid", "thr": 0.25}
    table = (tmp_path / "training" / "runs" / "comparison.md").read_text()
    assert "hybrid" in table
    assert "3.00" in table  # median position error from the canned records


def test_evaluate_heatmap_checkpoint_still_uses_decode_path(tmp_path, monkeypatch):
    from training import model_heatmap

    torch.manual_seed(0)
    net = model_heatmap.HeatmapNet()
    ckpt_path = tmp_path / "best.pt"
    torch.save(
        {"state_dict": net.state_dict(), "model": "heatmap", "input_size": 448, "conf_threshold": 0.5},
        ckpt_path,
    )

    img = blank_minimap()
    draw_player(img, (233, 200), 45.0)
    p1, p2 = tmp_path / "a_1.png", tmp_path / "b_1.png"
    cv2.imwrite(str(p1), img)
    cv2.imwrite(str(p2), blank_minimap(seed=1))
    samples = [
        Sample(str(p1), 467, 467, True, 233.0, 200.0, 45.0),
        Sample(str(p2), 467, 467, False, None, None, None),
    ]
    monkeypatch.setattr(evaluate.dataset, "load_samples", lambda d: samples)
    monkeypatch.setattr(evaluate.dataset, "split_samples", lambda s: ([], s))
    monkeypatch.chdir(tmp_path)

    evaluate.main(["--data", "unused", "--checkpoints", str(ckpt_path), "--device", "cpu"])

    table = (tmp_path / "training" / "runs" / "comparison.md").read_text()
    assert "heatmap" in table
    assert "median position error (px)" in table

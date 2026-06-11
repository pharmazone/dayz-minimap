"""Unit tests for the pure helpers in training.train — no models, no dataset dir."""

import pytest

from training.train import (
    angle_error_deg,
    parse_args,
    position_error_px,
    should_stop,
    summarize,
)


def test_parse_args_defaults():
    args = parse_args(["--model", "heatmap"])
    assert args.model == "heatmap"
    assert args.data == "dataset"
    assert args.epochs == 20
    assert args.batch_size == 32
    assert args.lr == 1e-3
    assert args.limit == 0
    assert args.workers == 0
    assert args.device == "auto"
    assert args.patience == 6
    assert args.out == "training/runs/heatmap"


def test_parse_args_out_follows_model():
    assert parse_args(["--model", "regression"]).out == "training/runs/regression"


def test_parse_args_explicit_values():
    args = parse_args(
        ["--model", "heatmap", "--out", "runs/x", "--epochs", "2", "--lr", "0.01", "--limit", "8"]
    )
    assert args.out == "runs/x"
    assert args.epochs == 2
    assert args.lr == 0.01
    assert args.limit == 8


def test_parse_args_requires_model():
    with pytest.raises(SystemExit):
        parse_args([])


def test_parse_args_rejects_unknown_model():
    with pytest.raises(SystemExit):
        parse_args(["--model", "yolo"])


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (0.0, 0.0, 0.0),
        (0.0, 360.0, 0.0),
        (10.0, 350.0, 20.0),
        (350.0, 10.0, 20.0),
        (90.0, 270.0, 180.0),
        (45.0, 60.0, 15.0),
        (359.0, 1.0, 2.0),
        (720.0, 0.0, 0.0),
    ],
)
def test_angle_error_deg(a, b, expected):
    assert angle_error_deg(a, b) == pytest.approx(expected)


def test_position_error_px_scales_by_original_size():
    # quarter-width offset on a 400px-wide original = 100px
    assert position_error_px((0.5, 0.5), (0.25, 0.5), 400, 400) == pytest.approx(100.0)
    # 3-4-5 triangle across a 300x400 original
    assert position_error_px((0.0, 0.0), (1.0, 1.0), 300, 400) == pytest.approx(500.0)
    assert position_error_px((0.3, 0.7), (0.3, 0.7), 467, 467) == 0.0


def test_should_stop_waits_for_patience():
    assert not should_stop([], 3)
    assert not should_stop([5.0, 4.0, 3.0], 3)  # still improving
    assert not should_stop([3.0, 4.0, 5.0], 3)  # only 2 epochs since best
    assert should_stop([3.0, 4.0, 5.0, 6.0], 3)  # 3 epochs since best
    assert should_stop([2.0, 9.0, 9.0, 9.0, 1.5, 3.0, 2.9, 1.6], 3)  # best at idx 4
    assert not should_stop([2.0, 9.0, 9.0, 1.5, 3.0, 2.9], 3)


def test_should_stop_plateau_counts_as_no_improvement():
    # ties keep the first occurrence as best
    assert should_stop([3.0, 3.0, 3.0, 3.0], 3)


def test_summarize_counts_presence_and_errors():
    records = [
        {"gt_present": True, "pred_present": True, "pos_err": 2.0, "ang_err": 10.0},
        {"gt_present": True, "pred_present": True, "pos_err": 4.0, "ang_err": 30.0},
        {"gt_present": True, "pred_present": False, "pos_err": 8.0, "ang_err": 50.0},  # abstain
        {"gt_present": False, "pred_present": True, "pos_err": None, "ang_err": None},  # FP
        {"gt_present": False, "pred_present": False, "pos_err": None, "ang_err": None},
    ]
    m = summarize(records)
    assert m["median_pos_err_px"] == 4.0
    assert m["p95_pos_err_px"] == 8.0
    assert m["median_angle_err_deg"] == 30.0
    assert m["presence_precision"] == pytest.approx(2 / 3)
    assert m["presence_recall"] == pytest.approx(2 / 3)
    assert m["abstain_rate_present"] == pytest.approx(1 / 3)


def test_summarize_empty_records():
    m = summarize([])
    assert m["median_pos_err_px"] == float("inf")
    assert m["p95_pos_err_px"] == float("inf")
    assert m["median_angle_err_deg"] == float("inf")
    assert m["presence_precision"] == 0.0
    assert m["presence_recall"] == 0.0
    assert m["abstain_rate_present"] == 0.0

"""Unit tests for training.train helpers and the calibrate CLI — no dataset dir."""

import pytest
import torch

from training.train import (
    angle_error_deg,
    calibrate_threshold,
    collect_eval_records,
    extend_train_samples,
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


def test_parse_args_extra_data_defaults_empty():
    assert parse_args(["--model", "heatmap"]).extra_data == []


def test_parse_args_extra_data_accepts_one_and_many():
    assert parse_args(["--model", "heatmap", "--extra-data", "hard_negatives"]).extra_data == [
        "hard_negatives"
    ]
    args = parse_args(
        ["--model", "heatmap", "--extra-data", "neg1", "--extra-data", "neg2"]
    )
    assert args.extra_data == ["neg1", "neg2"]


def test_extend_train_samples_appends_in_dir_order():
    calls = []

    def load_fn(d):
        calls.append(d)
        return [f"{d}-a", f"{d}-b"]

    train = ["t1", "t2"]
    out = extend_train_samples(train, ["d1", "d2"], load_fn=load_fn)
    assert out == ["t1", "t2", "d1-a", "d1-b", "d2-a", "d2-b"]
    assert calls == ["d1", "d2"]
    assert train == ["t1", "t2"]  # input list untouched


def test_extend_train_samples_is_deterministic():
    load_fn = lambda d: [f"{d}-x"]  # noqa: E731
    first = extend_train_samples(["t"], ["a", "b"], load_fn=load_fn)
    second = extend_train_samples(["t"], ["a", "b"], load_fn=load_fn)
    assert first == second == ["t", "a-x", "b-x"]


def test_extend_train_samples_no_dirs_unchanged():
    out = extend_train_samples(
        ["t1"], [], load_fn=lambda d: pytest.fail("must not load anything")
    )
    assert out == ["t1"]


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


# --- threshold calibration ---


def _rec(present: bool, conf: float) -> dict:
    return {
        "gt_present": present,
        "pred_present": False,
        "pos_err": None,
        "ang_err": None,
        "confidence": conf,
    }


def test_calibrate_threshold_clean_gap_separates_perfectly():
    # present 0.07-0.14 vs absent 0.007-0.013: the real BCE confidence regime
    records = [_rec(True, c) for c in (0.07, 0.10, 0.14)] + [
        _rec(False, c) for c in (0.007, 0.010, 0.013)
    ]
    thr = calibrate_threshold(records)
    assert 0.013 < thr < 0.07
    assert all((r["confidence"] >= thr) == r["gt_present"] for r in records)  # F1 = 1


def test_calibrate_threshold_overlap_picks_max_f1():
    # candidates 0.45/0.525/0.575/0.7 score F1 4/7, 4/6, 4/5, 2/4 -> 0.575 wins
    records = [_rec(True, c) for c in (0.4, 0.6, 0.8)] + [
        _rec(False, c) for c in (0.5, 0.55)
    ]
    assert calibrate_threshold(records) == pytest.approx(0.575)


def test_calibrate_threshold_tie_picks_middle_candidate():
    # candidates 0.3/0.7 both score F1 2/3 -> genuine tie; tied[len//2] is 0.7
    records = [_rec(True, 0.5), _rec(True, 0.9)] + [
        _rec(False, c) for c in (0.1, 0.5, 0.5)
    ]
    assert calibrate_threshold(records) == pytest.approx(0.7)


def test_calibrate_threshold_degenerate_returns_default():
    assert calibrate_threshold([]) == 0.5
    assert calibrate_threshold([], default=0.3) == 0.3
    # no gt_present record
    assert calibrate_threshold([_rec(False, 0.1), _rec(False, 0.9)]) == 0.5
    # no candidates: every confidence identical
    assert calibrate_threshold([_rec(True, 0.2), _rec(False, 0.2)]) == 0.5


class _StubModel:
    def eval(self):
        pass

    def __call__(self, x):
        return torch.zeros(x.shape[0], 1, 4, 4)


def test_collect_eval_records_carries_confidence():
    batch = {
        "image": torch.zeros(2, 3, 8, 8),
        "present": torch.tensor([1.0, 0.0]),
        "xy": torch.tensor([[0.5, 0.5], [0.0, 0.0]]),
        "sincos": torch.tensor([[0.0, 1.0], [0.0, 0.0]]),
        "orig_w": torch.tensor([100, 100]),
        "orig_h": torch.tensor([100, 100]),
    }

    def decode_fn(pred, thr):
        return [
            {"present": True, "xy_norm": (0.5, 0.5), "bearing_deg": 0.0, "confidence": 0.12},
            {"present": False, "xy_norm": (0.1, 0.1), "bearing_deg": 0.0, "confidence": 0.01},
        ]

    records = collect_eval_records(_StubModel(), decode_fn, [batch], torch.device("cpu"), 0.5)
    assert [r["confidence"] for r in records] == [0.12, 0.01]


# --- calibrate CLI (tiny random HeatmapNet checkpoint, monkeypatched records, cpu) ---


def test_calibrate_parse_args_defaults():
    from training import calibrate

    args = calibrate.parse_args(["--checkpoint", "x.pt"])
    assert args.checkpoint == "x.pt"
    assert args.data == "dataset"
    assert args.device == "cpu"
    with pytest.raises(SystemExit):
        calibrate.parse_args([])


def test_calibrate_cli_rewrites_checkpoint_in_place(tmp_path, monkeypatch):
    from training import calibrate, model_heatmap

    net = model_heatmap.HeatmapNet()
    ckpt_path = tmp_path / "best.pt"
    torch.save(
        {
            "state_dict": net.state_dict(),
            "model": "heatmap",
            "input_size": 448,
            "conf_threshold": 0.5,
            "extra": "keep-me",
        },
        ckpt_path,
    )

    records = [_rec(True, c) for c in (0.07, 0.10, 0.14)] + [
        _rec(False, c) for c in (0.007, 0.010, 0.013)
    ]
    monkeypatch.setattr(calibrate, "collect_eval_records", lambda *a, **k: records)
    monkeypatch.setattr(calibrate.dataset, "load_samples", lambda d: [])
    monkeypatch.setattr(calibrate.dataset, "split_samples", lambda s: ([], []))

    calibrate.main(["--checkpoint", str(ckpt_path), "--data", "unused"])

    ckpt = torch.load(ckpt_path, map_location="cpu")
    assert 0.013 < ckpt["conf_threshold"] < 0.07  # calibrated, inside the gap
    assert ckpt["model"] == "heatmap"
    assert ckpt["input_size"] == 448
    assert ckpt["extra"] == "keep-me"
    assert ckpt["state_dict"].keys() == net.state_dict().keys()

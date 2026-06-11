import ast
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from dayz_minimap import nn_detector
from dayz_minimap.detector import Detection
from training import model_heatmap
from training.export_onnx import export


@pytest.fixture(scope="module")
def onnx_model(tmp_path_factory):
    """Random-init HeatmapNet checkpoint exported to ONNX once per module."""
    torch.manual_seed(0)
    tmp = tmp_path_factory.mktemp("export")
    net = model_heatmap.HeatmapNet()
    ckpt = tmp / "best.pt"
    torch.save(
        {
            "state_dict": net.state_dict(),
            "model": "heatmap",
            "input_size": 448,
            "conf_threshold": 0.5,
        },
        ckpt,
    )
    out = tmp / "player_detector.onnx"
    export(ckpt, out)
    return net, out


def test_export_loads_in_cv2_dnn_and_matches_torch(onnx_model):
    net, out = onnx_model
    assert out.exists()
    net.eval()
    x = torch.rand(1, 3, 448, 448)
    with torch.no_grad():
        expected = net(x).numpy()
    dnn = cv2.dnn.readNetFromONNX(str(out))
    dnn.setInput(x.numpy())
    got = dnn.forward()
    assert got.shape == expected.shape
    assert float(np.abs(got - expected).max()) < 1e-3


def test_export_writes_calibration_sidecar(onnx_model):
    _, out = onnx_model
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta == {"conf_threshold": 0.5, "input_size": 448, "model": "heatmap"}


def test_detect_player_nn_returns_detection_or_none(onnx_model):
    _, out = onnx_model
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(448, 448, 3), dtype=np.uint8)
    det = nn_detector.detect_player_nn(img, model_path=str(out))
    assert det is None or isinstance(det, Detection)
    if det is not None:
        assert det.present is True
        assert 0 <= det.x < 448 and 0 <= det.y < 448
        assert 0.0 <= det.angle < 360.0
        assert 0.0 <= det.confidence <= 1.0
        assert (det.width, det.height) == (448, 448)


def test_numpy_decode_matches_torch_decode():
    torch.manual_seed(1)
    pred = torch.randn(4, 3, 112, 112)
    for i, expected in enumerate(model_heatmap.decode(pred, conf_threshold=0.5)):
        got = nn_detector.decode_heatmap(pred[i].numpy(), conf_threshold=0.5)
        assert got["present"] == expected["present"]
        assert got["confidence"] == pytest.approx(expected["confidence"], abs=1e-5)
        assert got["xy_norm"][0] == pytest.approx(expected["xy_norm"][0], abs=1e-5)
        assert got["xy_norm"][1] == pytest.approx(expected["xy_norm"][1], abs=1e-5)
        d = abs(got["bearing_deg"] - expected["bearing_deg"]) % 360.0
        assert min(d, 360.0 - d) < 1e-3


def test_nn_detector_does_not_import_torch():
    tree = ast.parse(Path(nn_detector.__file__).read_text())
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    assert "torch" not in mods

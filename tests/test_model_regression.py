import math

import pytest
import torch

from training.model_regression import RegressionNet, decode, regression_loss


@pytest.fixture(scope="module")
def net() -> RegressionNet:
    torch.manual_seed(0)
    return RegressionNet()


def _random_batch(b: int = 4) -> dict:
    torch.manual_seed(1)
    present = torch.tensor([1.0, 1.0, 0.0, 1.0])[:b]
    bearings = torch.rand(b) * 2 * math.pi
    return {
        "image": torch.rand(b, 3, 448, 448),
        "present": present,
        "xy": torch.rand(b, 2) * present.unsqueeze(1),
        "sincos": torch.stack([torch.sin(bearings), torch.cos(bearings)], dim=1)
        * present.unsqueeze(1),
    }


def test_forward_output_shapes_and_ranges(net):
    net.eval()
    with torch.no_grad():
        pred = net(torch.rand(2, 3, 448, 448))
    assert set(pred.keys()) == {"xy", "sincos", "presence"}
    assert pred["xy"].shape == (2, 2)
    assert pred["sincos"].shape == (2, 2)
    assert pred["presence"].shape == (2,)
    assert torch.all(pred["xy"] >= 0) and torch.all(pred["xy"] <= 1)
    norms = pred["sincos"].norm(dim=1)
    assert torch.allclose(norms, torch.ones(2), atol=1e-4)


def test_param_count_under_5m(net):
    assert sum(p.numel() for p in net.parameters()) < 5_000_000


def test_loss_finite_and_backward(net):
    net.train()
    batch = _random_batch()
    pred = net(batch["image"])
    loss = regression_loss(pred, batch)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    grad = net.xy_head.weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    net.zero_grad()


def test_decode_output_format():
    pred = {
        "xy": torch.tensor([[0.25, 0.75], [0.5, 0.5]]),
        "sincos": torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
        "presence": torch.tensor([5.0, 3.0]),
    }
    results = decode(pred, conf_threshold=0.5)
    assert len(results) == 2
    for r in results:
        assert set(r.keys()) == {"present", "xy_norm", "bearing_deg", "confidence"}
        assert isinstance(r["present"], bool)
        assert len(r["xy_norm"]) == 2
        assert all(0.0 <= v <= 1.0 for v in r["xy_norm"])
        assert 0.0 <= r["bearing_deg"] < 360.0
        assert 0.0 <= r["confidence"] <= 1.0
    assert results[0]["present"] is True
    assert results[0]["xy_norm"] == (0.25, 0.75)
    # sincos (0,1) -> bearing 0 (North), (1,0) -> 90 (East)
    assert results[0]["bearing_deg"] == pytest.approx(0.0)
    assert results[1]["bearing_deg"] == pytest.approx(90.0)


def test_decode_abstains_on_low_presence_logit():
    pred = {
        "xy": torch.tensor([[0.5, 0.5]]),
        "sincos": torch.tensor([[0.0, 1.0]]),
        "presence": torch.tensor([-10.0]),
    }
    (result,) = decode(pred, conf_threshold=0.5)
    assert result["present"] is False
    assert result["confidence"] < 0.01

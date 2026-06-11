import math

import torch

from training.model_heatmap import HeatmapNet, decode, heatmap_loss, render_target


def test_forward_shape_and_param_count():
    net = HeatmapNet()
    n_params = sum(p.numel() for p in net.parameters())
    print(f"HeatmapNet params: {n_params}")
    assert n_params < 2_500_000
    out = net(torch.randn(2, 3, 448, 448))
    assert out.shape == (2, 3, 112, 112)


def test_render_target_peak_and_absent_rows():
    xy = torch.tensor([[0.25, 0.75], [0.5, 0.5]])
    present = torch.tensor([1.0, 0.0])
    t = render_target(xy, present, out_size=112, sigma=2.0)
    assert t.shape == (2, 1, 112, 112)
    py, px = divmod(int(t[0, 0].argmax()), 112)
    assert (px, py) == (round(0.25 * 112), round(0.75 * 112))
    assert float(t[0, 0].max()) > 0.99
    assert float(t[1].abs().sum()) == 0.0


def test_heatmap_loss_finite_and_backward():
    pred = torch.randn(2, 3, 112, 112, requires_grad=True)
    batch = {
        "xy": torch.tensor([[0.4, 0.6], [0.0, 0.0]]),
        "present": torch.tensor([1.0, 0.0]),
        "sincos": torch.tensor([[0.6, 0.8], [0.0, 0.0]]),
    }
    loss = heatmap_loss(pred, batch)
    assert loss.dim() == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()


def test_decode_finds_planted_peak_and_bearing():
    xy = torch.tensor([[0.4, 0.6]])
    bearing = 143.0
    g = render_target(xy, torch.tensor([1.0]), out_size=112, sigma=2.0)
    pred = torch.zeros(1, 3, 112, 112)
    pred[:, 0:1] = g * 12.0 - 6.0  # peak logit ~6 (conf ~0.998), background ~-6
    pred[:, 1] = math.sin(math.radians(bearing))
    pred[:, 2] = math.cos(math.radians(bearing))
    (res,) = decode(pred, conf_threshold=0.5)
    assert res["present"] is True
    assert res["confidence"] > 0.9
    assert abs(res["xy_norm"][0] * 112 - 0.4 * 112) < 1.0
    assert abs(res["xy_norm"][1] * 112 - 0.6 * 112) < 1.0
    err = abs(res["bearing_deg"] - bearing) % 360.0
    assert min(err, 360.0 - err) < 2.0


def test_decode_abstains_on_flat_low_map():
    pred = torch.zeros(1, 3, 112, 112)
    pred[:, 0] = -8.0
    (res,) = decode(pred, conf_threshold=0.5)
    assert res["present"] is False
    assert res["confidence"] < 0.01

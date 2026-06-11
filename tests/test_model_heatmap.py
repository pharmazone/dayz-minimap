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


def test_render_target_exact_one_at_nearest_center_pixel():
    # off-grid center: continuous gaussian max is <1.0, the focal-loss positive
    # pixel must still be exactly 1.0
    xy = torch.tensor([[0.4, 0.6], [0.3, 0.3]])
    present = torch.tensor([1.0, 0.0])
    t = render_target(xy, present, out_size=112, sigma=2.0)
    px, py = round(0.4 * 112), round(0.6 * 112)
    assert float(t[0, 0, py, px]) == 1.0
    assert float(t[1].abs().sum()) == 0.0


def test_heatmap_loss_prefers_true_peak_over_uniform_low():
    xy = torch.tensor([[0.4, 0.6]])
    present = torch.tensor([1.0])
    batch = {"xy": xy, "present": present, "sincos": torch.tensor([[0.6, 0.8]])}
    g = render_target(xy, present, out_size=112, sigma=2.0)
    good = torch.zeros(1, 3, 112, 112)
    good[:, 0:1] = g * 12.0 - 6.0  # high logit at the peak, low elsewhere
    good[:, 1] = 0.6
    good[:, 2] = 0.8
    bad = good.clone()
    bad[:, 0] = -4.0  # uniform low map
    assert float(heatmap_loss(good, batch)) < float(heatmap_loss(bad, batch))


def test_heatmap_loss_absent_only_batch_finite():
    pred = torch.randn(2, 3, 32, 32, requires_grad=True)
    batch = {
        "xy": torch.zeros(2, 2),
        "present": torch.zeros(2),
        "sincos": torch.zeros(2, 2),
    }
    loss = heatmap_loss(pred, batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(pred.grad).all()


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


def test_sincos_term_scales_with_centernet_normalization():
    # The sin/cos L1 must be normalized by num_pos (CenterNet convention), not by
    # mask size — otherwise its gradients are ~30x weaker than the focal term's
    # and the angle channels never train (observed: 76deg val angle error).
    xy = torch.tensor([[0.5, 0.5], [0.25, 0.75]])
    present = torch.ones(2)
    target = render_target(xy, present, out_size=112)
    sincos = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    batch = {"xy": xy, "present": present, "sincos": sincos}
    heat = torch.full((2, 1, 112, 112), -8.0)

    sc_match = sincos.view(2, 2, 1, 1).expand(2, 2, 112, 112)
    loss_match = heatmap_loss(torch.cat([heat, sc_match], dim=1), batch)
    loss_mismatch = heatmap_loss(torch.cat([heat, -sc_match], dim=1), batch)
    assert float(loss_mismatch - loss_match) > 5.0

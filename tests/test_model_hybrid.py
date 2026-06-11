import numpy as np
import torch

from synthetic import blank_minimap, draw_player, draw_waypoint
from training.dataset import bearing_to_sincos
from training.model_hybrid import (
    CONTEXT,
    CROP_SIZE,
    CropNet,
    crop_loss,
    crops_to_tensor,
    detect_player_hybrid,
    extract_crop,
    find_proposals,
)

EXPECTED_PX = 0.031 * 467  # blank_minimap() is 467x467, ~14.5px marker


def _dist(p, q):
    return ((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) ** 0.5


def test_find_proposals_recalls_player_disc():
    img = blank_minimap()
    draw_player(img, (300, 180), angle_deg=45)

    props = find_proposals(img, EXPECTED_PX)

    assert props
    assert min(_dist(p, (300, 180)) for p in props) <= 2.0


def test_find_proposals_proposes_waypoint_ring_too():
    img = blank_minimap()
    draw_player(img, (330, 300), angle_deg=90)
    draw_waypoint(img, (120, 120), tail_angle_deg=40)

    props = find_proposals(img, EXPECTED_PX)

    # recall over precision: the decoy ring must be proposed alongside the disc
    assert len(props) >= 2
    assert min(_dist(p, (330, 300)) for p in props) <= 2.0
    assert min(_dist(p, (120, 120)) for p in props) <= 10.0


def test_find_proposals_keeps_corner_disc():
    img = blank_minimap()
    # bottom-right corner (the originals' HUD area): real labels exist here,
    # so recall-first proposals must not blanket-mask the region
    draw_player(img, (443, 443), angle_deg=0)

    props = find_proposals(img, EXPECTED_PX)

    assert props
    assert min(_dist(p, (443, 443)) for p in props) <= 2.0


def test_find_proposals_recovers_disc_merged_with_ring():
    img = blank_minimap()
    draw_player(img, (200, 200), angle_deg=0)
    draw_waypoint(img, (211, 200), tail_angle_deg=0)  # ring overlaps the disc

    props = find_proposals(img, EXPECTED_PX)

    # merged blob centroid drifts off the disc; the distance-transform peak
    # proposal must still land on the solid disc center
    assert props
    assert min(_dist(p, (200, 200)) for p in props) <= 5.0


def test_extract_crop_shape_and_dtype():
    img = blank_minimap()
    crop = extract_crop(img, 200.0, 150.0, CONTEXT * EXPECTED_PX)
    assert crop.shape == (CROP_SIZE, CROP_SIZE, 3)
    assert crop.dtype == np.uint8


def test_extract_crop_replicates_border_at_corner():
    img = np.zeros((100, 100, 3), np.uint8)
    img[:] = (40, 80, 120)

    crop = extract_crop(img, 0.0, 0.0, 24.0)

    assert crop.shape == (CROP_SIZE, CROP_SIZE, 3)
    # zero/constant padding would leave black in the out-of-image quadrants
    assert (crop == np.array([40, 80, 120], np.uint8)).all()


def test_cropnet_outputs_and_param_count():
    torch.manual_seed(0)
    net = CropNet()
    assert sum(p.numel() for p in net.parameters()) <= 400_000

    out = net(torch.rand(5, 3, 32, 32))

    assert set(out) == {"logit", "sincos"}
    assert out["logit"].shape == (5,)
    assert out["sincos"].shape == (5, 2)
    assert torch.allclose(out["sincos"].norm(dim=1), torch.ones(5), atol=1e-4)


def test_crop_loss_finite_and_backward_mixed_batch():
    torch.manual_seed(0)
    net = CropNet()
    pred = net(torch.rand(4, 3, 32, 32))
    batch = {
        "is_player": torch.tensor([1.0, 0.0, 1.0, 0.0]),
        "sincos": torch.tensor([[0.6, 0.8], [0.0, 0.0], [1.0, 0.0], [0.0, 0.0]]),
    }

    loss = crop_loss(pred, batch)

    assert loss.dim() == 0
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)

    neg_only = {"is_player": torch.zeros(2), "sincos": torch.zeros(2, 2)}
    assert torch.isfinite(crop_loss(net(torch.rand(2, 3, 32, 32)), neg_only))


def test_detect_player_hybrid_returns_none_on_blank():
    torch.manual_seed(0)
    assert detect_player_hybrid(blank_minimap(), CropNet(), conf_threshold=0.5) is None


def test_detect_player_hybrid_finds_disc_then_abstains():
    img = blank_minimap(seed=3)
    img_angle = 30.0
    bearing = (img_angle + 90.0) % 360.0  # image angle 0 = +x/right = compass East
    draw_player(img, (300, 180), angle_deg=img_angle)

    props = find_proposals(img, EXPECTED_PX)
    assert len(props) == 1
    crop = extract_crop(img, props[0][0], props[0][1], CONTEXT * EXPECTED_PX)
    batch = {
        "is_player": torch.ones(1),
        "sincos": torch.tensor([bearing_to_sincos(bearing)]),
    }

    torch.manual_seed(0)
    net = CropNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    net.train()
    for _ in range(30):
        opt.zero_grad()
        loss = crop_loss(net(crops_to_tensor(crop[None])), batch)
        loss.backward()
        opt.step()

    det = detect_player_hybrid(img, net, conf_threshold=0.5, device="cpu")

    assert det is not None
    assert abs(det["x"] - 300) <= 2.0
    assert abs(det["y"] - 180) <= 2.0
    err = abs(det["bearing_deg"] - bearing) % 360.0
    assert min(err, 360.0 - err) <= 15.0
    assert 0.5 <= det["confidence"] <= 1.0

    assert detect_player_hybrid(img, net, conf_threshold=det["confidence"] + 1e-3) is None

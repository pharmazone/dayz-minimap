import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from training.dataset import (
    MinimapDataset,
    Sample,
    bearing_to_sincos,
    load_samples,
    session_id,
    sincos_to_bearing,
    split_samples,
)

REAL_DATASET = Path(__file__).resolve().parent.parent / "dataset"


def write_pair(d, name, w=64, h=64, present=True, x=32, y=16, angle=143.0):
    img = np.zeros((h, w, 3), np.uint8)
    img[:, :, 0] = 200
    cv2.imwrite(str(d / name), img)
    meta = {
        "image": name,
        "width": w,
        "height": h,
        "marker_px": 4.0,
        "player": {
            "present": present,
            "x": x if present else None,
            "y": y if present else None,
            "angle_deg": angle if present else None,
            "confidence": 0.9 if present else None,
        },
        "source": "human",
        "needs_review": False,
    }
    (d / name).with_suffix(".json").write_text(json.dumps(meta))


def test_load_samples_present_and_absent(tmp_path):
    write_pair(tmp_path, "bbb_2.png", present=True, x=32, y=16, angle=143.0)
    write_pair(tmp_path, "aaa_1.png", present=False)
    samples = load_samples(tmp_path)
    assert [Path(s.path).name for s in samples] == ["aaa_1.png", "bbb_2.png"]  # sorted
    absent, present = samples
    assert not absent.present
    assert absent.x is None and absent.y is None and absent.bearing_deg is None
    assert present.present
    assert (present.x, present.y, present.bearing_deg) == (32.0, 16.0, 143.0)
    assert (present.width, present.height) == (64, 64)


def test_session_id_strips_rotation_prefix_and_frame():
    assert session_id("abc_12.png") == "abc"
    assert session_id("90-abc_12.png") == "abc"
    assert session_id("180-abc_12.png") == "abc"
    assert session_id("270-abc_999.png") == "abc"
    uuid = "088f8503-4c97-4519-97a2-614f9755c979"
    assert session_id(f"{uuid}_1023.png") == uuid
    assert session_id(f"90-{uuid}_1023.png") == uuid


def make_sample(name):
    return Sample(path=f"/data/{name}", width=64, height=64, present=True, x=1.0, y=1.0, bearing_deg=0.0)


def test_split_samples_grouped_by_session_and_deterministic():
    samples = []
    for sid in ["s1", "s2", "s3", "s4", "s5", "s6"]:
        for frame in [1, 2]:
            for prefix in ["", "90-", "180-", "270-"]:
                samples.append(make_sample(f"{prefix}{sid}_{frame}.png"))
    train, val = split_samples(samples, val_fraction=0.3, seed=42)
    assert len(train) + len(val) == len(samples)
    assert train and val
    train_sessions = {session_id(Path(s.path).name) for s in train}
    val_sessions = {session_id(Path(s.path).name) for s in val}
    assert not train_sessions & val_sessions  # a session never straddles the split
    train2, val2 = split_samples(samples, val_fraction=0.3, seed=42)
    assert [s.path for s in train2] == [s.path for s in train]
    assert [s.path for s in val2] == [s.path for s in val]


def test_bearing_sincos_roundtrip():
    assert bearing_to_sincos(0.0) == (0.0, 1.0)
    s, c = bearing_to_sincos(90.0)
    assert math.isclose(s, 1.0) and math.isclose(c, 0.0, abs_tol=1e-12)
    for deg in [0.0, 90.0, 180.0, 270.0, 359.0, 143.5]:
        assert math.isclose(sincos_to_bearing(*bearing_to_sincos(deg)), deg, abs_tol=1e-9)


def test_minimap_dataset_item(tmp_path):
    write_pair(tmp_path, "aaa_1.png", w=64, h=64, present=True, x=32, y=16, angle=90.0)
    write_pair(tmp_path, "bbb_1.png", present=False)
    ds = MinimapDataset(load_samples(tmp_path), input_size=32)
    item = ds[0]
    assert item["image"].shape == (3, 32, 32)
    assert item["image"].dtype == torch.float32
    assert item["image"].max() <= 1.0
    assert item["present"].dtype == torch.float32 and item["present"].item() == 1.0
    assert torch.allclose(item["xy"], torch.tensor([0.5, 0.25]))
    assert torch.allclose(item["sincos"], torch.tensor([1.0, 0.0]), atol=1e-6)
    assert item["path"].endswith("aaa_1.png")
    assert (item["orig_w"], item["orig_h"]) == (64, 64)
    absent = ds[1]
    assert absent["present"].item() == 0.0
    assert torch.equal(absent["xy"], torch.zeros(2))
    assert torch.equal(absent["sincos"], torch.zeros(2))


def test_minimap_dataset_augment_stays_in_range(tmp_path):
    write_pair(tmp_path, "aaa_1.png")
    item = MinimapDataset(load_samples(tmp_path), input_size=32, augment=True)[0]
    assert item["image"].shape == (3, 32, 32)
    assert 0.0 <= item["image"].min() and item["image"].max() <= 1.0


def test_real_dataset_counts():
    # 5094 sidecars, 2 of them stale (image dropped by human) and skipped
    samples = load_samples(REAL_DATASET)
    assert len(samples) == 5092
    assert sum(1 for s in samples if not s.present) == 88

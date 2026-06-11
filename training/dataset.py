"""Dataset loading, session-grouped splitting and torch Dataset for the NN detector."""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

_ROT_PREFIX = re.compile(r"^(90|180|270)-")


@dataclass
class Sample:
    path: str
    width: int
    height: int
    present: bool
    x: float | None
    y: float | None
    bearing_deg: float | None  # compass bearing: 0 = North/up, clockwise


def load_samples(dataset_dir: str | Path) -> list[Sample]:
    samples = []
    for json_path in sorted(Path(dataset_dir).glob("*.json")):
        if not json_path.with_suffix(".png").exists():
            continue  # stale sidecar — image was dropped from the dataset
        meta = json.loads(json_path.read_text())
        player = meta["player"]
        present = bool(player["present"])
        angle = player.get("angle_deg") if present else None
        samples.append(
            Sample(
                path=str(json_path.with_suffix(".png")),
                width=int(meta["width"]),
                height=int(meta["height"]),
                present=present,
                x=float(player["x"]) if present else None,
                y=float(player["y"]) if present else None,
                bearing_deg=float(angle) if angle is not None else None,
            )
        )
    return samples


def session_id(filename: str) -> str:
    name = _ROT_PREFIX.sub("", Path(filename).name)
    return name.rsplit("_", 1)[0]


def split_samples(
    samples: list[Sample], val_fraction: float = 0.15, seed: int = 42
) -> tuple[list[Sample], list[Sample]]:
    counts: dict[str, int] = {}
    for s in samples:
        sid = session_id(Path(s.path).name)
        counts[sid] = counts.get(sid, 0) + 1
    sessions = sorted(counts)
    random.Random(seed).shuffle(sessions)
    target = val_fraction * len(samples)
    val_sessions = set()
    taken = 0
    for sid in sessions:
        if taken >= target:
            break
        val_sessions.add(sid)
        taken += counts[sid]
    train = [s for s in samples if session_id(Path(s.path).name) not in val_sessions]
    val = [s for s in samples if session_id(Path(s.path).name) in val_sessions]
    return train, val


def bearing_to_sincos(deg: float) -> tuple[float, float]:
    rad = math.radians(deg)
    return math.sin(rad), math.cos(rad)


def sincos_to_bearing(s: float, c: float) -> float:
    return math.degrees(math.atan2(s, c)) % 360


class MinimapDataset(torch.utils.data.Dataset):
    def __init__(self, samples: list[Sample], input_size: int = 448, augment: bool = False):
        self.samples = samples
        self.input_size = input_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        s = self.samples[i]
        img = cv2.imread(s.path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(s.path)
        img = cv2.resize(img, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        img = img.astype(np.float32) / 255.0
        if self.augment:
            # photometric only — geometric augmentation would break bearings/coords
            img = np.clip(img * random.uniform(0.8, 1.2) + random.uniform(-0.1, 0.1), 0.0, 1.0)
        xy = torch.zeros(2, dtype=torch.float32)
        sincos = torch.zeros(2, dtype=torch.float32)
        if s.present:
            # uniform square resize: original-pixel fraction == resized-pixel fraction
            xy = torch.tensor([s.x / s.width, s.y / s.height], dtype=torch.float32)
            if s.bearing_deg is not None:
                sincos = torch.tensor(bearing_to_sincos(s.bearing_deg), dtype=torch.float32)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))),
            "present": torch.tensor(float(s.present), dtype=torch.float32),
            "xy": xy,
            "sincos": sincos,
            "path": s.path,
            "orig_w": s.width,
            "orig_h": s.height,
        }

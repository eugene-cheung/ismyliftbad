from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from squatcv.view_invariant import normalize_torso_mid_shoulder_per_frame, rotate_yaw_y


def resample_time(x: np.ndarray, target: int = 64) -> np.ndarray:
    """x: (C, T, V) -> (C, target, V)"""
    c, t, v = x.shape
    if t == target:
        return x.astype(np.float32)
    if t <= 1:
        return np.repeat(x.astype(np.float32), target, axis=1)
    xp = np.linspace(0.0, float(t - 1), target, dtype=np.float32)
    idx = np.arange(t, dtype=np.float32)
    out = np.zeros((c, target, v), dtype=np.float32)
    for ci in range(c):
        for vi in range(v):
            out[ci, :, vi] = np.interp(xp, idx, x[ci, :, vi])
    return out


class SquatPoseDataset(Dataset):
    def __init__(
        self,
        manifest_path: Path,
        target_frames: int = 64,
        *,
        augment_yaw: bool = True,
        aug_max_deg: float = 45.0,
        renormalize_after_aug: bool = True,
        seed: int | None = None,
    ):
        self.items = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        self.target_frames = target_frames
        self.augment_yaw = augment_yaw
        self.aug_max_deg = aug_max_deg
        self.renormalize_after_aug = renormalize_after_aug
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.items[i]
        x = np.load(row["npyPath"]).astype(np.float32)
        x = resample_time(x, self.target_frames)
        if self.augment_yaw and self.aug_max_deg > 0:
            deg = float(self._rng.uniform(-self.aug_max_deg, self.aug_max_deg))
            x = rotate_yaw_y(x, np.deg2rad(deg))
            if self.renormalize_after_aug:
                x = normalize_torso_mid_shoulder_per_frame(x)
        y = torch.tensor(row["labels"], dtype=torch.float32)
        return torch.from_numpy(x.astype(np.float32)), y

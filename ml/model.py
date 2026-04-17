from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as f

from squatcv.graph import build_adjacency, normalize_dad


def _adj_tensor(device: torch.device) -> torch.Tensor:
    a = normalize_dad(build_adjacency())
    return torch.from_numpy(a).float().to(device)


class SpatialGCN(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.fc = nn.Linear(c_in, c_out, bias=True)

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        # x: N,C,T,V
        n, c, t, v = x.shape
        y = x.permute(0, 2, 3, 1).contiguous()  # N,T,V,C
        y = torch.einsum("vu,ntvc->ntuc", a, y)
        y = self.fc(y)
        return y.permute(0, 3, 1, 2).contiguous()


class STGCNBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int = 9):
        super().__init__()
        pad = kernel // 2
        self.spatial = SpatialGCN(c_in, c_out)
        self.bn_s = nn.BatchNorm2d(c_out)
        self.temp = nn.Conv2d(c_out, c_out, (kernel, 1), padding=(pad, 0))
        self.bn_t = nn.BatchNorm2d(c_out)
        self.res = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        y = self.spatial(x, a)
        y = self.bn_s(y)
        y = f.relu(y)
        y = self.temp(y)
        y = self.bn_t(y)
        y = f.relu(y)
        r = self.res(x) if isinstance(self.res, nn.Conv2d) else x
        return y + r


class SquatSTGCN(nn.Module):
    """Multi-label skeleton classifier on **3D** joints (x,y,z per node) + auxiliary UI logits."""

    def __init__(self, c_in: int = 3, v: int = 10, t_embed: int = 64, hidden: int = 64, num_labels: int = 5):
        super().__init__()
        self.register_buffer("dummy", torch.zeros(1))  # device hint
        self.stem = STGCNBlock(c_in, hidden)
        self.b1 = STGCNBlock(hidden, hidden)
        self.b2 = STGCNBlock(hidden, hidden)
        self.pool = nn.AdaptiveAvgPool2d((1, v))
        self.fc = nn.Linear(hidden * v, num_labels)
        self.fc_ui = nn.Linear(hidden * v, 3)

    def forward(self, x: torch.Tensor, a: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if a is None:
            a = _adj_tensor(x.device)
        y = self.stem(x, a)
        y = self.b1(y, a)
        y = self.b2(y, a)
        y = self.pool(y)
        y = y.flatten(1)
        logits = self.fc(y)
        ui = self.fc_ui(y)
        return logits, ui


def load_adj_for_inference(device: torch.device) -> torch.Tensor:
    return _adj_tensor(device)


def model_input_from_numpy(x: np.ndarray, device: torch.device) -> torch.Tensor:
    """x shape (C,T,V) -> (1,C,T,V) float tensor."""
    t = torch.from_numpy(x.astype(np.float32)).unsqueeze(0).to(device)
    return t

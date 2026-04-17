"""
Example ablation: zero out ankle nodes (local indices 6,7) and compare logits.

  python scripts/ablation_mask_ankles.py --npy data/pose/1.npy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml.dataset import resample_time
from ml.model import SquatSTGCN, load_adj_for_inference, model_input_from_numpy

_CKPT = ROOT / "checkpoints" / "stgcn.pt"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--npy", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    x = np.load(args.npy)
    x = resample_time(x, 64)
    xt = model_input_from_numpy(x, device)
    a = load_adj_for_inference(device)

    def run(inp: torch.Tensor) -> np.ndarray:
        m = SquatSTGCN().to(device)
        ckpt = _CKPT
        if ckpt.is_file():
            try:
                d = torch.load(ckpt, map_location=device, weights_only=False)
            except TypeError:
                d = torch.load(ckpt, map_location=device)
            if "model" in d:
                m.load_state_dict(d["model"], strict=True)
        m.eval()
        with torch.no_grad():
            logits, _ = m(inp, a)
            return torch.sigmoid(logits).squeeze(0).cpu().numpy()

    full_p = run(xt)

    x2 = x.copy()
    x2[:, :, 6] = 0
    x2[:, :, 7] = 0
    xt2 = model_input_from_numpy(x2, device)
    mask_p = run(xt2)

    names = ["good_lift", "depth_fail", "downward_motion", "soft_lockout", "foot_movement"]
    print("full: ", dict(zip(names, full_p.tolist(), strict=True)))
    print("mask: ", dict(zip(names, mask_p.tolist(), strict=True)))
    print("delta:", dict(zip(names, (mask_p - full_p).tolist(), strict=True)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

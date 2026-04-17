"""
Train multi-label ST-GCN from manifest.json (see scripts/build_manifest.py).

Example:
  python ml/train.py --manifest data/training/manifest.json --epochs 30 --device cpu
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.dataset import SquatPoseDataset
from ml.model import SquatSTGCN, load_adj_for_inference

_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CKPT = _ROOT / "checkpoints" / "stgcn.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, default=Path("data/training/manifest.json"))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=_DEFAULT_CKPT)
    p.add_argument("--no-yaw-aug", action="store_true", help="Disable random yaw rotation augmentation")
    p.add_argument(
        "--aug-max-deg",
        type=float,
        default=45.0,
        help="Uniform yaw augmentation in [-aug-max-deg, aug-max-deg] (vertical axis)",
    )
    p.add_argument("--aug-seed", type=int, default=None, help="RNG seed for yaw (default: nondeterministic)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    ds = SquatPoseDataset(
        args.manifest,
        augment_yaw=not args.no_yaw_aug,
        aug_max_deg=args.aug_max_deg,
        seed=args.aug_seed,
    )
    if len(ds) == 0:
        print("Manifest empty; run scripts/build_manifest.py after annotations + npy export.")
        return 1
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=len(ds) > args.batch_size,
    )

    model = SquatSTGCN().to(device)
    a = load_adj_for_inference(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    bce = nn.BCEWithLogitsLoss()

    args.out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        n = 0
        for xb, yb in dl:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            logits, ui = model(xb, a)
            loss = bce(logits, yb)
            loss.backward()
            opt.step()
            total += float(loss.item()) * xb.size(0)
            n += xb.size(0)
        print(f"epoch {epoch+1}/{args.epochs} loss={total/max(n,1):.4f}")

    torch.save({"model": model.state_dict(), "num_labels": 5}, args.out)
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

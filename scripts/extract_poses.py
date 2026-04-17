"""
Extract MediaPipe pose tensors for every video row in SQLite (data/pose/{id}.npy).

Run from project root:
  python scripts/extract_poses.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from squatcv.mediapipe_run import extract_pose_sequence, sequence_to_stgcn_array


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    args = p.parse_args()

    import sqlite3

    db_path = ROOT / "squat_annotations.db"
    if not db_path.is_file():
        print("No database; register videos via API first.")
        return 1

    pose_dir = args.data_root / "pose"
    pose_dir.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path)
    rows = conn.execute("SELECT id, rel_path FROM videos").fetchall()
    conn.close()

    for vid, rel in rows:
        video_path = (args.data_root / rel).resolve()
        if not video_path.is_file():
            print(f"skip missing file id={vid} {video_path}")
            continue
        frames, _, _, _, _ = extract_pose_sequence(video_path)
        x = sequence_to_stgcn_array(frames)
        out = pose_dir / f"{vid}.npy"
        np.save(out, x)
        print(f"wrote {out} shape={x.shape}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
Build training manifest JSON from annotations + pose .npy files.

  python scripts/build_manifest.py --out data/training/manifest.json
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml.dataset import resample_time
from squatcv.labels import LABEL_KEYS


def labels_vector(labels_json: str) -> list[float]:
    import json as js

    d = js.loads(labels_json)
    return [1.0 if d.get(k) else 0.0 for k in LABEL_KEYS]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "data" / "training" / "manifest.json")
    p.add_argument("--target-frames", type=int, default=64)
    args = p.parse_args()

    db_path = ROOT / "squat_annotations.db"
    pose_dir = ROOT / "data" / "pose"
    if not db_path.is_file():
        print("No database.")
        return 1

    conn = sqlite3.connect(db_path)
    ann = conn.execute(
        "SELECT id, video_id, start_frame, hole_frame, end_frame, labels_json FROM annotations"
    ).fetchall()
    conn.close()

    manifest: list[dict] = []
    for aid, video_id, sf, hf, ef, lj in ann:
        npy = pose_dir / f"{video_id}.npy"
        if not npy.is_file():
            print(f"skip annotation video_id={video_id}: missing {npy}")
            continue
        full = np.load(npy)
        s = max(0, int(sf))
        e = min(full.shape[1], int(ef) + 1)
        if e <= s:
            print(f"skip bad range video_id={video_id} [{s},{e})")
            continue
        clip = full[:, s:e, :]
        clip = resample_time(clip, args.target_frames)
        clip_dir = args.out.parent / "clips_npy"
        clip_dir.mkdir(parents=True, exist_ok=True)
        clip_path = clip_dir / f"v{video_id}_a{aid}.npy"
        np.save(clip_path, clip)
        manifest.append(
            {
                "npyPath": str(clip_path.resolve()),
                "videoId": video_id,
                "startFrame": sf,
                "holeFrame": hf,
                "endFrame": ef,
                "labels": labels_vector(lj),
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {len(manifest)} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

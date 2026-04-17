"""Extract per-frame landmarks from a video file using MediaPipe Pose.

Uses ``pose_world_landmarks`` so each joint has **3D** coordinates (x, y, z) in
meters in MediaPipe's world frame (y up). These are stacked as three ST-GCN
channels so the network sees volumetric motion, not 2D image space alone.
Image-space 2D landmarks are kept only for visualization overlays.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from squatcv.graph import MEDIAPIPE_INDICES, NUM_NODES
from squatcv.view_invariant import (
    interpolate_bad_frames,
    low_confidence_frame_mask,
    normalize_torso_mid_shoulder_per_frame,
)


@dataclass
class FrameLandmarks:
    frame_index: int
    time_sec: float
    points: np.ndarray  # (NUM_NODES, 4) x,y,z,visibility (subset of pose)


def extract_pose_sequence(
    video_path: str | Path,
    max_frames: int | None = None,
    model_complexity: int = 1,
) -> tuple[list[dict[str, Any]], float, int, int, int]:
    """
    Returns:
      frames: list of dicts with xyzv per global landmark index (33) or None if missing
      fps, width, height, total_read_frames
    """
    import mediapipe as mp

    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    mp_pose = mp.solutions.pose
    frames_out: list[dict[str, Any]] = []
    idx = 0

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=model_complexity,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if max_frames is not None and idx >= max_frames:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            t = idx / fps if fps > 0 else 0.0
            entry: dict[str, Any] = {
                "frameIndex": idx,
                "timeSec": t,
                "landmarks": None,
                "imageLandmarks": None,
            }
            if res.pose_world_landmarks:
                lm = res.pose_world_landmarks.landmark
                arr = np.zeros((33, 4), dtype=np.float32)
                for i in range(33):
                    p = lm[i]
                    arr[i] = (p.x, p.y, p.z, p.visibility)
                entry["landmarks"] = arr.tolist()
            if res.pose_landmarks:
                plm = res.pose_landmarks.landmark
                img = np.zeros((33, 3), dtype=np.float32)
                for i in range(33):
                    q = plm[i]
                    img[i] = (q.x, q.y, q.visibility)
                entry["imageLandmarks"] = img.tolist()
            frames_out.append(entry)
            idx += 1

    cap.release()
    return frames_out, fps, width, height, idx


def sequence_to_stgcn_array(
    frames: list[dict[str, Any]],
    *,
    hip_vis_thresh: float = 0.65,
    knee_vis_thresh: float = 0.55,
    eps_torso: float = 1e-3,
) -> np.ndarray:
    """
    Build **(C=3, T, V)** world **x, y, z** tensor for the ST-GCN graph.

    Per frame: translate by **mid-hip** (hips 23/24). Then temporal **interpolation**
    on frames where hip or knee visibility is low (spotter/occlusion). Finally
    **per-frame** scale by ``||mid_shoulder||`` (mid-hip at origin ⇒ torso length).
    """
    t = len(frames)
    c, v = 3, NUM_NODES
    x = np.zeros((c, t, v), dtype=np.float32)

    for ti, fr in enumerate(frames):
        lm = fr.get("landmarks")
        if lm is None:
            continue
        arr = np.asarray(lm, dtype=np.float32)
        if arr.shape[0] < 33:
            continue
        hip_mid = (arr[23, :3] + arr[24, :3]) * 0.5
        for local_i, glob_i in enumerate(MEDIAPIPE_INDICES):
            p = arr[glob_i, :3] - hip_mid
            x[:, ti, local_i] = p

    bad = low_confidence_frame_mask(
        frames,
        hip_vis_thresh=hip_vis_thresh,
        knee_vis_thresh=knee_vis_thresh,
    )
    x = interpolate_bad_frames(x, bad)
    x = normalize_torso_mid_shoulder_per_frame(x, eps=eps_torso)
    return x

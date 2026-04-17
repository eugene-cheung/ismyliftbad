"""
View-invariant 3D skeleton preprocessing for ST-GCN.

Pipeline (best defaults for meet footage):

1. **Mid-hip translation** — subtract mean(left_hip, right_hip) each frame (in ``mediapipe_run``).
2. **Low-confidence frames** — if hip or knee visibility drops (separate hip vs knee thresholds),
   mark the frame; **linear interpolation along time** fills the whole skeleton slice (keeps ``T``
   aligned with video / labels).
3. **Per-frame torso scale** — ``||mid_shoulder||`` with mid-hip at origin = mid-shoulder to
   mid-hip distance; divide all joints that frame. Robust to zoom; near-zero denominators use
   the median torso length of the clip.
4. **Training augmentation** — yaw about **y** in the DataLoader; then re-apply (3) for numerical
   stability (length preserved under rotation, division is cheap).
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Local ST-GCN node indices (see squatcv.graph.MEDIAPIPE_INDICES order):
LS, RS, LH, RH = 0, 1, 2, 3

# MediaPipe pose landmark indices (full 33-body model)
MP_L_HIP, MP_R_HIP = 23, 24
MP_L_KNEE, MP_R_KNEE = 25, 26


def low_confidence_frame_mask(
    frames: list[dict[str, Any]],
    *,
    hip_vis_thresh: float = 0.65,
    knee_vis_thresh: float = 0.55,
) -> np.ndarray:
    """
    True = frame should be filled by temporal interpolation (spotter / bad track).

    Uses min(L,R) visibility for hips and knees so one occluded side triggers repair.
    Frames with no ``landmarks`` are treated as low-confidence.
    """
    t = len(frames)
    bad = np.ones(t, dtype=bool)
    for i, fr in enumerate(frames):
        lm = fr.get("landmarks")
        if lm is None:
            continue
        arr = np.asarray(lm, dtype=np.float32)
        if arr.shape[0] < 33:
            continue
        v_hip = min(float(arr[MP_L_HIP, 3]), float(arr[MP_R_HIP, 3]))
        v_knee = min(float(arr[MP_L_KNEE, 3]), float(arr[MP_R_KNEE, 3]))
        bad[i] = (v_hip < hip_vis_thresh) or (v_knee < knee_vis_thresh)
    return bad


def interpolate_bad_frames(x: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Linearly interpolate (3,T,V) along time for columns where ``bad[t]`` is True."""
    if x.size == 0 or not bad.any():
        return x.astype(np.float32)
    t = x.shape[1]
    good = ~bad
    if not good.any():
        return x.astype(np.float32)
    t_all = np.arange(t, dtype=np.float32)
    good_t = t_all[good]
    bad_t = t_all[bad]
    out = x.astype(np.float32).copy()
    _, _, v = x.shape
    if good_t.size == 1:
        gi = int(good_t[0])
        out[:, bad, :] = out[:, gi : gi + 1, :]
        return out
    for vi in range(v):
        for c in range(3):
            fp = out[c, good, vi]
            out[c, bad, vi] = np.interp(bad_t, good_t, fp)
    return out


def normalize_torso_mid_shoulder_per_frame(x: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """
    Mid-hip already at origin. Torso length = ``|| (p_LS + p_RS) / 2 ||`` in 3D per frame.
    Scale each frame independently (zoom / height invariance).
    """
    if x.size == 0:
        return x
    ms = (x[:, :, LS] + x[:, :, RS]) * 0.5
    torso = np.linalg.norm(ms, axis=0).astype(np.float32)
    valid = torso > eps
    med = float(np.median(torso[valid])) if valid.any() else 1.0
    med = max(med, eps)
    s = np.where(valid, torso, med)
    s = np.maximum(s, eps)
    return (x / s[np.newaxis, :, np.newaxis]).astype(np.float32)


def rotate_yaw_y(x: np.ndarray, angle_rad: float) -> np.ndarray:
    """
    Rotate every (x,y,z) joint about the **y** (vertical) axis by ``angle_rad``.
    x' = cos*x + sin*z, z' = -sin*x + cos*z.
    """
    if x.size == 0 or angle_rad == 0.0:
        return x.astype(np.float32)
    c = np.float32(np.cos(angle_rad))
    s = np.float32(np.sin(angle_rad))
    out = x.astype(np.float32).copy()
    x0, x2 = out[0].copy(), out[2].copy()
    out[0] = c * x0 + s * x2
    out[2] = (-s * x0 + c * x2).astype(np.float32)
    return out

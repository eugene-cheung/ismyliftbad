"""ST-GCN node subset and spatial adjacency (MediaPipe pose indices -> graph nodes)."""

from __future__ import annotations

import numpy as np

# Order: L shoulder, R shoulder, L hip, R hip, L knee, R knee, L ankle, R ankle, L foot, R foot
MEDIAPIPE_INDICES = [11, 12, 23, 24, 25, 26, 27, 28, 31, 32]

NUM_NODES = len(MEDIAPIPE_INDICES)

# Undirected edges as pairs of local node indices (0..NUM_NODES-1)
EDGES = [
    (0, 2),
    (1, 3),
    (2, 3),
    (0, 1),
    (2, 4),
    (3, 5),
    (4, 6),
    (5, 7),
    (6, 8),
    (7, 9),
]


def build_adjacency() -> np.ndarray:
    """Symmetric adjacency with self-loops, shape (NUM_NODES, NUM_NODES)."""
    a = np.zeros((NUM_NODES, NUM_NODES), dtype=np.float32)
    for i, j in EDGES:
        a[i, j] = 1.0
        a[j, i] = 1.0
    np.fill_diagonal(a, 1.0)
    return a


def normalize_dad(a: np.ndarray) -> np.ndarray:
    """D^{-1/2} A D^{-1/2}"""
    d = a.sum(axis=1, keepdims=True).clip(min=1e-6)
    d_inv_sqrt = np.power(d, -0.5)
    return d_inv_sqrt * a * d_inv_sqrt.T

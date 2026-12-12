"""Image pair selection for feature matching.

Spatial pairing uses the camera position priors: each image is matched
only with its nearest neighbours, which cuts matching time from O(N^2) to
O(N k) for large blocks.
"""

from __future__ import annotations

import numpy as np


def spatial_pairs(xyz: np.ndarray, k: int, max_distance: float | None = None, chunk: int = 2048) -> np.ndarray:
    """Unique (i, j) pairs, i < j, of each point with its k nearest neighbours.

    Distances are computed in chunks so memory stays bounded for many
    thousands of images.
    """
    xyz = np.asarray(xyz, float)
    n = len(xyz)
    if n < 2:
        return np.zeros((0, 2), np.int64)
    k = min(k, n - 1)
    sq = np.sum(xyz**2, axis=1)
    out = []
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d2 = sq[s:e, None] + sq[None, :] - 2.0 * xyz[s:e] @ xyz.T
        d2[np.arange(e - s), np.arange(s, e)] = np.inf
        nn = np.argpartition(d2, k - 1, axis=1)[:, :k]
        rows = np.repeat(np.arange(s, e), k)
        cols = nn.ravel()
        if max_distance is not None:
            ok = d2[rows - s, cols] <= max_distance**2
            rows, cols = rows[ok], cols[ok]
        out.append(np.stack([rows, cols], axis=1))
    p = np.concatenate(out)
    p = np.sort(p, axis=1)
    return np.unique(p, axis=0)


def sequential_pairs(n: int, overlap: int) -> np.ndarray:
    i = np.repeat(np.arange(n), overlap)
    j = i + np.tile(np.arange(1, overlap + 1), n)
    ok = j < n
    return np.stack([i[ok], j[ok]], axis=1)


def exhaustive_pairs(n: int) -> np.ndarray:
    i, j = np.triu_indices(n, k=1)
    return np.stack([i, j], axis=1)

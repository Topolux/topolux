"""Local shape features of a point cloud from voxel neighbourhoods.

Points are binned into cubic voxels; each voxel's neighbourhood is itself
and its 26 neighbours. The covariance of the points in it gives the usual
eigenvalue features (linearity, planarity, scattering) and the normal. All
sums per voxel are array operations; the neighbourhoods and the 3 x 3 eigen
problems run in the compiled core (NumPy fallback: 27 sorted lookups).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from topolux import accel

_BITS = 21  # voxel index range per axis: 2 million voxels


@dataclass
class Features:
    count: np.ndarray  # points in the neighbourhood
    linearity: np.ndarray
    planarity: np.ndarray
    scattering: np.ndarray
    verticality: np.ndarray  # 0 for a horizontal surface, 1 for a wall
    normal: np.ndarray  # (N, 3), z >= 0
    voxel: np.ndarray  # voxel index of each point (into the unique voxels)
    mean_values: np.ndarray | None = None  # neighbourhood mean of the extra per-point values


def _keys(ijk: np.ndarray) -> np.ndarray:
    return (ijk[:, 0] << (2 * _BITS)) | (ijk[:, 1] << _BITS) | ijk[:, 2]


def voxel_features(xyz: np.ndarray, voxel: float, values: np.ndarray | None = None,
                   origin: np.ndarray | None = None) -> Features:
    """Shape features of every point; ``values`` (one per point) are averaged over the same neighbourhood.

    ``origin`` fixes the voxel grid (default: the lowest corner of ``xyz``), so that the points of
    one tile get the same voxels as in the whole cloud.
    """
    xyz = np.asarray(xyz, np.float64)
    n = len(xyz)
    if n == 0:
        z = np.zeros(0)
        return Features(z.astype(np.int64), z, z, z, z, np.zeros((0, 3)), z.astype(np.int64))
    lo = xyz.min(axis=0) if origin is None else np.asarray(origin, np.float64)
    ijk = np.floor((xyz - lo) / voxel).astype(np.int64) + 1
    if ijk.max() >= (1 << _BITS) - 1:
        raise ValueError(f"point cloud too large for voxel size {voxel} m")
    key, inv = np.unique(_keys(ijk), return_inverse=True)
    inv = inv.ravel()
    m = len(key)
    c = xyz - xyz.mean(axis=0)  # centred for numerical stability
    cnt = np.bincount(inv, minlength=m).astype(np.float64)
    s1 = np.stack([np.bincount(inv, c[:, a], m) for a in range(3)], 1)
    pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    s2 = np.stack([np.bincount(inv, c[:, a] * c[:, b], m) for a, b in pairs], 1)
    sv = np.bincount(inv, np.asarray(values, np.float64), m) if values is not None else None
    feat, normal, mv = accel.voxel_features(key, _BITS, cnt, s1, s2, sv)
    return Features(feat[inv, 0].astype(np.int64), feat[inv, 1], feat[inv, 2], feat[inv, 3], feat[inv, 4],
                    normal[inv], inv, mv[inv] if mv is not None else None)

"""Simplified meshes for drawing while the view moves, or when a mesh is larger than the drawing budget.

Vertex clustering: the vertices in each cell of a 3D grid become one vertex
(their mean), faces whose corners fall in fewer than three cells disappear.
It keeps the texture mapping of the faces that remain, so a textured mesh
still looks right, only with less geometric detail. Picking and snapping
always use the full mesh.
"""

from __future__ import annotations

import numpy as np


def surface_area(V: np.ndarray, F: np.ndarray) -> float:
    if not len(F):
        return 0.0
    A, B, C = (V[F[:, k]] for k in range(3))
    return float(0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1).sum())


def cluster(V: np.ndarray, F: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertices merged per grid cell of side ``cell``: new vertices, new faces and the kept face indices."""
    lo = V.min(axis=0)
    g = np.floor((V - lo) / cell).astype(np.int64)
    key = (g[:, 0] << 42) | (g[:, 1] << 21) | g[:, 2]
    uniq, inv = np.unique(key, return_inverse=True)
    inv = inv.reshape(-1)
    cnt = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    NV = np.stack([np.bincount(inv, V[:, k], minlength=len(uniq)) for k in range(3)], axis=1) / cnt[:, None]
    NF = inv[F]
    keep = (NF[:, 0] != NF[:, 1]) & (NF[:, 1] != NF[:, 2]) & (NF[:, 0] != NF[:, 2])
    return NV, NF[keep].astype(np.int32), np.flatnonzero(keep)


def simplify(index, max_faces: int):
    """A :class:`topolux.draw3d.MeshIndex` with at most about ``max_faces`` faces (the same one when smaller)."""
    from topolux.draw3d import MeshIndex

    n = index.n_faces
    if n <= max_faces or n == 0:
        return index
    V, F = index.vertices, index.faces
    # a surface of area A in cells of side s has about 2 A / s^2 triangles
    cell = (2.0 * surface_area(V, F) / max(max_faces, 1)) ** 0.5 or 1e-3
    for _ in range(8):
        NV, NF, kept = cluster(V, F, cell)
        if len(NF) <= max_faces * 1.15:
            break
        cell *= (len(NF) / max_faces) ** 0.5 * 1.05
    return MeshIndex(NV, NF, index.offset,
                     uv=None if index.uv is None else index.uv[kept],
                     page=None if index.page is None else index.page[kept], pages=index.pages,
                     colors=None if index.colors is None else index.colors[kept],
                     feature_angle=index.feature_angle)


class MeshLevels:
    """A mesh with simplified versions, made when first asked for and kept."""

    def __init__(self, index):
        self.index = index
        self._levels: dict[int, object] = {}

    def at_most(self, max_faces: int):
        if self.index is None or self.index.n_faces <= max_faces:
            return self.index
        # round the budget so nearby budgets share one simplified mesh
        key = int(2 ** round(np.log2(max(max_faces, 1000))))
        if key not in self._levels:
            self._levels[key] = simplify(self.index, key)
        return self._levels[key]

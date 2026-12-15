"""2.5D surface mesh from a DSM grid."""

from __future__ import annotations

import math

import numpy as np

from topolux.mesh.mesh import Mesh
from topolux.raster.grid import GridSpec

# working bytes per mesh node: vertex, index, heights, masks and two triangles
NODE_BYTES = 160


def step_for(spec: GridSpec, max_faces: int | None) -> int:
    """Grid step (in cells) that keeps the mesh under ``max_faces`` triangles and within the memory budget."""
    from topolux.core import memory

    nodes = memory.count_for(NODE_BYTES, 0.5)
    if max_faces:
        nodes = min(nodes, max(max_faces // 2, 1))
    return max(1, math.ceil(math.sqrt(spec.nrows * spec.ncols / max(nodes, 1))))


def mesh_from_dsm(grid: np.ndarray, spec: GridSpec, step: int = 1, max_faces: int | None = None) -> Mesh:
    """Triangulate the DSM cell centres every ``step`` cells.

    Each quad of four valid nodes becomes two triangles, split along the
    diagonal with the smaller height difference, which keeps roof edges and
    walls straight. ``max_faces`` raises the step when needed.
    """
    step = max(int(step), step_for(spec, max_faces))
    rows = np.arange(0, spec.nrows, step)
    cols = np.arange(0, spec.ncols, step)
    z = np.asarray(grid[np.ix_(rows, cols)], dtype=np.float64)
    valid = np.isfinite(z)
    idx = np.full(z.shape, -1, np.int64)
    idx[valid] = np.arange(int(valid.sum()))
    xs = spec.x_left + (cols + 0.5) * spec.res
    ys = spec.y_top - (rows + 0.5) * spec.res
    X, Y = np.meshgrid(xs, ys)
    verts = np.column_stack([X[valid], Y[valid], z[valid]])
    v00, v01, v10, v11 = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    ok = (v00 >= 0) & (v01 >= 0) & (v10 >= 0) & (v11 >= 0)
    z00, z01, z10, z11 = z[:-1, :-1], z[:-1, 1:], z[1:, :-1], z[1:, 1:]
    main = np.abs(z00 - z11) <= np.abs(z01 - z10)  # split along v00-v11
    a, b, c, d = v00[ok], v01[ok], v10[ok], v11[ok]
    m = main[ok]
    t1 = np.where(m[:, None], np.stack([a, c, d], 1), np.stack([a, c, b], 1))
    t2 = np.where(m[:, None], np.stack([a, d, b], 1), np.stack([c, d, b], 1))
    faces = np.concatenate([t1, t2]).astype(np.int32)
    return Mesh(verts, faces).compact()

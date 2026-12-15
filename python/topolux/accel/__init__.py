"""Kernel dispatch: compiled C++ core when available, NumPy otherwise.

Usage::

    from topolux import accel
    grid, count = accel.rasterize(xyz, x_left, y_top, res, nrows, ncols, "max")

Set the environment variable ``TOPOLUX_NATIVE=0`` (or ``compute.native =
false`` in the project file) to force the NumPy path.
"""

from __future__ import annotations

import os

import numpy as np

from topolux.accel import _numpy

try:  # pragma: no cover - depends on the build
    from topolux import _core  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    _core = None

_use_native = _core is not None and os.environ.get("TOPOLUX_NATIVE", "1") != "0"


def native_available() -> bool:
    return _core is not None


def using_native() -> bool:
    return _use_native


def set_native(enabled: bool) -> None:
    """Switch between the compiled core and NumPy at runtime."""
    global _use_native
    _use_native = bool(enabled) and _core is not None


def set_threads(n: int) -> None:
    if _core is not None and n > 0:
        _core.set_num_threads(int(n))


def backend_name() -> str:
    return "native" if _use_native else "numpy"


def rasterize(xyz, x_left, y_top, res, nrows, ncols, reducer="max"):
    xyz = np.ascontiguousarray(xyz, dtype=np.float64)
    if _use_native:
        return _core.rasterize(xyz, float(x_left), float(y_top), float(res), int(nrows), int(ncols), reducer)
    return _numpy.rasterize(xyz, x_left, y_top, res, nrows, ncols, reducer)


def fill_nodata(grid, iterations):
    grid = np.ascontiguousarray(grid, dtype=np.float32)
    if _use_native:
        return _core.fill_nodata(grid, int(iterations))
    return _numpy.fill_nodata(grid, iterations)


def minmax_filter(grid, radius, take_max):
    """Square-window erosion (``take_max=False``) or dilation of a float grid."""
    grid = np.ascontiguousarray(grid, dtype=np.float32)
    if _use_native:
        return _core.minmax_filter(grid, int(radius), bool(take_max))
    return _numpy.minmax_filter(grid, radius, take_max)


def _motion(motion, readout):
    """Rolling shutter motion for the kernels (None for a global shutter pose)."""
    if motion is None or not readout or readout <= 0:
        return None, 0.0
    return np.ascontiguousarray(motion, dtype=np.float64).reshape(6), float(readout)


def ortho_update(dsm, x_left, y_top, res, brown, R, t, image, best, out, edge_margin=0.05, motion=None, readout=0.0):
    """See :func:`topolux.accel._numpy.ortho_update`. ``best`` and ``out`` change in place.

    ``motion`` and ``readout`` (s) apply the rolling shutter model of the pose.
    """
    if image.ndim == 2:
        image = image[:, :, None]
    motion, readout = _motion(motion, readout)
    if _use_native:
        return _core.ortho_update(
            np.ascontiguousarray(dsm, dtype=np.float32), float(x_left), float(y_top), float(res),
            np.ascontiguousarray(brown, dtype=np.float64), np.ascontiguousarray(R, dtype=np.float64),
            np.ascontiguousarray(t, dtype=np.float64), np.ascontiguousarray(image, dtype=np.uint8),
            best, out, float(edge_margin), motion, readout,
        )
    return _numpy.ortho_update(dsm, x_left, y_top, res, brown, R, t, image, best, out, edge_margin, motion, readout)


def ortho_accumulate(dsm, x_left, y_top, res, brown, R, t, image, best, wsum, acc, edge_margin=0.02, blend=0.05,
                     visibility=True, buffer_scale=1.0, occlusion_tol=1.0, motion=None, readout=0.0):
    """True-orthophoto accumulation; ``best``, ``wsum`` and ``acc`` change in place.

    ``image`` is uint8, or float32 where NaN marks pixels not to use.
    ``motion`` and ``readout`` (s) apply the rolling shutter model of the pose.
    """
    if image.ndim == 2:
        image = image[:, :, None]
    args = (float(edge_margin), float(blend), bool(visibility), float(buffer_scale), float(occlusion_tol),
            *_motion(motion, readout))
    if _use_native:
        floating = image.dtype.kind == "f"
        fn = _core.ortho_accumulate_f32 if floating else _core.ortho_accumulate
        return fn(
            np.ascontiguousarray(dsm, dtype=np.float32), float(x_left), float(y_top), float(res),
            np.ascontiguousarray(brown, dtype=np.float64), np.ascontiguousarray(R, dtype=np.float64),
            np.ascontiguousarray(t, dtype=np.float64),
            np.ascontiguousarray(image, dtype=np.float32 if floating else np.uint8), best, wsum, acc, *args,
        )
    return _numpy.ortho_accumulate(np.asarray(dsm, np.float32), x_left, y_top, res, np.asarray(brown, float),
                                   np.asarray(R, float), np.asarray(t, float), image, best, wsum, acc, *args)


def face_views(V, F, brown, R, t, width, height, buffer_scale=1.0, depth_tol=0.01, edge_margin=0.01):
    """Per-face view quality of one image: (score (M,), uv (M, 6)); score 0 = face not usable."""
    V = np.ascontiguousarray(V, dtype=np.float64)
    F = np.ascontiguousarray(F, dtype=np.int32)
    score = np.zeros(len(F), np.float32)
    uv = np.zeros((len(F), 6), np.float32)
    args = (np.ascontiguousarray(brown, dtype=np.float64), np.ascontiguousarray(R, dtype=np.float64),
            np.ascontiguousarray(t, dtype=np.float64), int(width), int(height), score, uv, float(buffer_scale),
            float(depth_tol), float(edge_margin))
    if _use_native:
        _core.face_views(V, F, *args)
    else:
        _numpy.face_views(V, F, *args)
    return score, uv


def voxel_features(keys, bits, cnt, s1, s2, sv=None):
    """Neighbourhood shape features per voxel: (feat m x 5, normal m x 3, mean value or None)."""
    keys = np.ascontiguousarray(keys, dtype=np.int64)
    cnt = np.ascontiguousarray(cnt, dtype=np.float64)
    s1 = np.ascontiguousarray(s1, dtype=np.float64)
    s2 = np.ascontiguousarray(s2, dtype=np.float64)
    if _use_native:
        m = len(keys)
        feat, normal = np.empty((m, 5)), np.empty((m, 3))
        svv = np.ascontiguousarray(sv, dtype=np.float64) if sv is not None else np.empty(0)
        mv = np.empty(m) if sv is not None else np.empty(0)
        _core.voxel_features(keys, int(bits), cnt, s1, s2, svv, feat, normal, mv)
        return feat, normal, (mv if sv is not None else None)
    return _numpy.voxel_features(keys, bits, cnt, s1, s2, sv)


def voxel_fusion(origin, cell):
    """Voxel fusion of stereo depth maps: see :class:`topolux.accel._numpy.VoxelFusion`."""
    ox, oy, oz = (float(v) for v in origin)
    if _use_native and hasattr(_core, "VoxelFusion"):
        return _NativeFusion(_core.VoxelFusion(ox, oy, oz, float(cell)))
    return _numpy.VoxelFusion(ox, oy, oz, cell)


class _NativeFusion:
    """Puts the arrays in the layout the compiled ``VoxelFusion`` takes."""

    def __init__(self, impl):
        self._f = impl

    @property
    def pairs(self) -> int:
        return self._f.pairs

    @property
    def voxels(self) -> int:
        return self._f.voxels

    def add_points(self, xyz, rgb) -> int:
        return self._f.add_points(np.ascontiguousarray(xyz, np.float64).reshape(-1, 3),
                                  np.ascontiguousarray(rgb, np.uint8).reshape(-1, 3))

    def add_disparity(self, disp, rgb, vertical, intr, M, b) -> int:
        return self._f.add_disparity(np.ascontiguousarray(disp, np.float32), np.ascontiguousarray(rgb, np.uint8),
                                     int(bool(vertical)), np.ascontiguousarray(intr, np.float64),
                                     np.ascontiguousarray(M, np.float64), np.ascontiguousarray(b, np.float64))

    def result(self, min_support: int):
        xyz, rgb, support = self._f.result(int(min_support))
        return np.asarray(xyz).reshape(-1, 3), np.asarray(rgb).reshape(-1, 3), np.asarray(support).reshape(-1)


def contour_lines(grid, levels):
    """Contour lines of a float grid (NaN = no data) at ``levels``.

    Returns ``(level_index, closed, offsets, xy)``: line ``i`` has the points
    ``xy[offsets[i]:offsets[i + 1]]`` in grid units (x = column, y = row of the
    nodes) and keeps higher ground on its right (x right, y down).
    """
    grid = np.ascontiguousarray(grid, dtype=np.float32)
    levels = np.ascontiguousarray(levels, dtype=np.float64).ravel()
    if _use_native:
        return _core.contour_lines(grid, levels)
    return _numpy.contour_lines(grid, levels)


def nearest_distances(ref, query, cell, max_dist=np.inf):
    """Distance from each query point to the nearest reference point and its index.

    ``cell`` is the side of the search grid (about the reference spacing or a
    few times it). Beyond ``max_dist`` the distance is NaN and the index -1.
    Centre the coordinates near the origin for precision.
    """
    ref = np.ascontiguousarray(ref, dtype=np.float64).reshape(-1, 3)
    query = np.ascontiguousarray(query, dtype=np.float64).reshape(-1, 3)
    if _use_native:
        d, i = _core.nearest_distances(ref, query, float(cell), float(max_dist))
        return np.asarray(d).reshape(-1), np.asarray(i).reshape(-1)
    return _numpy.nearest_distances(ref, query, float(cell), float(max_dist))


def normals_at(pts, core, radius):
    """Unit normal (z >= 0) of the points within ``radius`` of each core point and their number.

    A zero normal where fewer than 3 points are in reach.
    """
    pts = np.ascontiguousarray(pts, dtype=np.float64).reshape(-1, 3)
    core = np.ascontiguousarray(core, dtype=np.float64).reshape(-1, 3)
    if _use_native:
        n, c = _core.normals_at(pts, core, float(radius))
        return np.asarray(n).reshape(-1, 3), np.asarray(c).reshape(-1)
    return _numpy.normals_at(pts, core, float(radius))


def cylinder_stats(pts, core, normal, radius, half_length):
    """Number, mean and standard deviation of the positions along each normal of the
    points in the cylinder of ``radius`` and half length ``half_length`` around it."""
    pts = np.ascontiguousarray(pts, dtype=np.float64).reshape(-1, 3)
    core = np.ascontiguousarray(core, dtype=np.float64).reshape(-1, 3)
    normal = np.ascontiguousarray(normal, dtype=np.float64).reshape(-1, 3)
    if _use_native:
        c, m, s = _core.cylinder_stats(pts, core, normal, float(radius), float(half_length))
        return np.asarray(c).reshape(-1), np.asarray(m).reshape(-1), np.asarray(s).reshape(-1)
    return _numpy.cylinder_stats(pts, core, normal, float(radius), float(half_length))


def segment_planes(xyz, radius, max_angle, max_dist, min_points):
    """Planes of a point cloud by region growing (roofs, walls).

    ``xyz`` should be centred near the origin (subtract the mean) so that the
    sums stay precise. Neighbours are the points within ``radius``; a point
    joins a region when its normal is within ``max_angle`` (radians) of the
    region's plane and it lies within ``max_dist`` of the plane. Returns
    ``(labels, planes, normals, curvature)``: label per point (-1: none),
    planes ``(k, 4)`` as ``a x + b y + c z + d = 0`` with unit normals.
    """
    xyz = np.ascontiguousarray(xyz, dtype=np.float64).reshape(-1, 3)
    if _use_native:
        lab, planes, normal, curv = _core.segment_planes(xyz, float(radius), float(max_angle), float(max_dist),
                                                         int(min_points))
        return (np.asarray(lab).reshape(-1), np.asarray(planes).reshape(-1, 4), np.asarray(normal).reshape(-1, 3),
                np.asarray(curv).reshape(-1))
    return _numpy.segment_planes(xyz, float(radius), float(max_angle), float(max_dist), int(min_points))


def _rings(xy, ring_offsets):
    return (np.ascontiguousarray(xy, dtype=np.float64).reshape(-1, 2),
            np.ascontiguousarray(ring_offsets, dtype=np.int64).ravel())


def polygon_mask(xy, ring_offsets, x_left, y_top, res, nrows, ncols):
    """uint8 mask of the cells whose centres lie inside the rings (even-odd rule)."""
    xy, ro = _rings(xy, ring_offsets)
    if _use_native:
        return _core.polygon_mask(xy, ro, float(x_left), float(y_top), float(res), int(nrows), int(ncols))
    return _numpy.polygon_mask(xy, ro, x_left, y_top, res, int(nrows), int(ncols))


def points_in_polygon(points, xy, ring_offsets):
    """uint8 flag per (x, y) point: inside the rings (even-odd rule)."""
    pts = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 2)
    xy, ro = _rings(xy, ring_offsets)
    if _use_native:
        return _core.points_in_polygon(pts, xy, ro)
    return _numpy.points_in_polygon(pts, xy, ro)


def mesh_bvh(V, F):
    """Ray casting index of a triangle mesh: ``.intersect(origins, directions, tmin, tmax)``
    returns the ray parameter, face and barycentric (u, v) of the nearest hit
    (NaN and -1 for a miss); ``.faces_near(point, radius)`` the faces whose
    bounding box comes within ``radius`` of ``point``."""
    V = np.ascontiguousarray(V, np.float64).reshape(-1, 3)
    F = np.ascontiguousarray(F, np.int32).reshape(-1, 3)
    if _use_native and hasattr(_core, "MeshBvh"):
        return _NativeBvh(_core.MeshBvh(V, F))
    return _numpy.MeshRays(V, F)


class _NativeBvh:
    def __init__(self, impl):
        self._b = impl

    @property
    def n_faces(self) -> int:
        return self._b.n_faces

    def intersect(self, origins, directions, tmin, tmax):
        t, f, uv = self._b.intersect(np.ascontiguousarray(origins, np.float64).reshape(-1, 3),
                                     np.ascontiguousarray(directions, np.float64).reshape(-1, 3),
                                     float(tmin), float(tmax))
        return np.asarray(t), np.asarray(f), np.asarray(uv).reshape(-1, 2)

    def faces_near(self, point, radius):
        return np.asarray(self._b.faces_near(np.ascontiguousarray(point, np.float64).reshape(3), float(radius)))


class PackedPages:
    """Texture pages packed once for :func:`render_mesh` (saves copying them on every frame)."""

    def __init__(self, pages):
        self.pages = [np.ascontiguousarray(p, np.uint8) for p in (pages or [])]
        sizes = [p.shape[0] * p.shape[1] * 3 for p in self.pages]
        self.data = np.concatenate([p.reshape(-1) for p in self.pages]) if self.pages else np.zeros(1, np.uint8)
        self.offset = np.cumsum([0, *sizes[:-1]]).astype(np.int64) if self.pages else np.zeros(0, np.int64)
        self.width = np.array([p.shape[1] for p in self.pages], np.int32)
        self.height = np.array([p.shape[0] for p in self.pages], np.int32)

    def __len__(self):
        return len(self.pages)


def render_mesh(V, F, uv, page, pages, face_rgb, cam, R, f, cx, cy, near_z, background, width, height):
    """Colour (h, w, 3), depth and face id of a mesh seen from ``cam`` with rotation ``R``
    (rows: right, down, forward), focal ``f`` and principal point ``cx, cy`` in pixels.

    ``uv`` (faces, 3, 2) and ``page`` (faces,) map faces to the RGB ``pages``
    (a list, or :class:`PackedPages`) of a texture atlas; without them, or for
    a face whose page is -1, the face is drawn in ``face_rgb`` (or grey),
    shaded by its angle to the view.
    """
    V = np.ascontiguousarray(V, np.float64).reshape(-1, 3)
    F = np.ascontiguousarray(F, np.int32).reshape(-1, 3)
    uv = None if uv is None else np.ascontiguousarray(uv, np.float32).reshape(-1, 3, 2)
    page = None if page is None else np.ascontiguousarray(page, np.int32).reshape(-1)
    face_rgb = None if face_rgb is None else np.ascontiguousarray(face_rgb, np.uint8).reshape(-1, 3)
    packed = pages if isinstance(pages, PackedPages) else None
    if not (_use_native and hasattr(_core, "render_mesh")):
        plain = packed.pages if packed is not None else [np.ascontiguousarray(p, np.uint8) for p in (pages or [])]
        return _numpy.render_mesh(V, F, uv, page, plain, face_rgb, cam, R, f, cx, cy, near_z, background,
                                  width, height)
    if packed is None:
        packed = PackedPages(pages)
    rgb = np.empty((int(height), int(width), 3), np.uint8)
    depth = np.empty((int(height), int(width)), np.float32)
    face = np.empty((int(height), int(width)), np.int32)
    _core.render_mesh(V, F, uv, page, packed.data, packed.offset, packed.width, packed.height, face_rgb,
                      np.ascontiguousarray(cam, np.float64).reshape(3),
                      np.ascontiguousarray(R, np.float64).reshape(3, 3),
                      float(f), float(cx), float(cy), float(near_z), np.asarray(background, np.uint8).reshape(3),
                      rgb, depth, face)
    return rgb, depth, face


def census_sgm(left, right, dmin, nd, p1=200, p2=3200, uniqueness=10, max_diff=1):
    """Census semi-global matching of rectified grey images on the CPU.

    Disparity (left column minus right column) in 1/16 pixel as int16,
    -32768 where invalid, searched over ``dmin .. dmin + nd - 1``. Costs are
    census (9 x 7) Hamming distances summed over a 5 x 5 window. The GPU
    path (:mod:`topolux.dense.cuda`) runs the same kernels and gives the same
    values.
    """
    left = np.ascontiguousarray(left, dtype=np.uint8)
    right = np.ascontiguousarray(right, dtype=np.uint8)
    args = (int(dmin), int(nd), int(p1), int(p2), int(uniqueness), int(max_diff))
    if _use_native:
        return np.asarray(_core.census_sgm(left, right, *args))
    return _numpy.census_sgm(left, right, *args)


def octree_levels(cells, max_depth):
    """COPC octree level (uint8) of each point.

    ``cells`` (n, 3) are integer cells of the finest grid (``128 * 2**max_depth``
    per axis), in the order in which points claim cells: a point stays at the
    first level whose node still has its cell free (128^3 cells per node), the
    rest stay at ``max_depth``.
    """
    cells = np.ascontiguousarray(cells, dtype=np.int32).reshape(-1, 3)
    if _use_native:
        return np.asarray(_core.octree_levels(cells, int(max_depth)))
    return _numpy.octree_levels(cells, int(max_depth))

"""Rule-based point classification into ASPRS classes.

The rules use height above the terrain model, local shape (voxel
covariance features) and colour:

* noise: far below the terrain, or isolated;
* ground: within ``ground_threshold`` of the terrain;
* building: thin surfaces (roofs and walls) high enough above the ground,
  not green, forming a connected footprint of at least ``building_min_area``;
* vegetation: green or not a thin surface, split into low, medium and high by height;
* everything else stays unclassified (cars, fences, street furniture).

No training data is needed, so the result is predictable; a learned
classifier can be added later as a plugin with the same output.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from topolux.classify.features import voxel_features
from topolux.classify.labels import label

ASPRS = {1: "unclassified", 2: "ground", 3: "low vegetation", 4: "medium vegetation", 5: "high vegetation",
         6: "building", 7: "low noise"}


@dataclass
class ClassifyParams:
    voxel: float = 0.5  # m, neighbourhood of the shape features
    ground_threshold: float = 0.3  # m
    low_vegetation_max: float = 0.5  # m above ground
    medium_vegetation_max: float = 2.0
    building_min_height: float = 2.0
    building_min_area: float = 15.0  # m2
    linearity_max: float = 0.8
    scattering_max: float = 0.08
    green_min: float = 0.04  # excess green (2g - r - b) / (r + g + b)
    noise_below: float = 1.0  # m under the terrain
    min_neighbours: int = 4  # fewer points around a point make it noise


def excess_green(rgb: np.ndarray) -> np.ndarray:
    c = np.asarray(rgb, np.float64)
    s = c.sum(axis=1)
    return np.where(s > 0, (2 * c[:, 1] - c[:, 0] - c[:, 2]) / np.maximum(s, 1e-9), 0.0)


@dataclass
class _Parts:
    hag: np.ndarray
    known: np.ndarray
    noise: np.ndarray
    ground: np.ndarray
    above: np.ndarray
    planar: np.ndarray
    green: np.ndarray

    def candidates(self, p: ClassifyParams) -> np.ndarray:
        """Points that may be roofs or walls."""
        return self.above & self.planar & ~self.green & (self.hag >= p.building_min_height)


def _parts(xyz, rgb, ground_z, p: ClassifyParams, origin) -> _Parts:
    n = len(xyz)
    hag = xyz[:, 2] - np.asarray(ground_z, np.float64)
    known = np.isfinite(hag)
    f = voxel_features(xyz, p.voxel, excess_green(rgb) if rgb is not None else None, origin=origin)
    # colour averaged over the neighbourhood: single pixels are too noisy
    green = f.mean_values >= p.green_min if rgb is not None else np.zeros(n, bool)
    noise = known & (hag < -p.noise_below) | (f.count < p.min_neighbours)
    ground = known & ~noise & (np.abs(hag) <= p.ground_threshold)
    above = known & ~noise & ~ground & (hag > 0)
    # thin surfaces (roofs, walls); thin lines such as wires are not buildings
    planar = (f.scattering <= p.scattering_max) & (f.linearity <= p.linearity_max)
    return _Parts(hag, known, noise, ground, above, planar, green)


def _cells(xyz, origin, cell: float):
    ci = ((xyz[:, 0] - origin[0]) / cell).astype(np.int64)
    ri = ((xyz[:, 1] - origin[1]) / cell).astype(np.int64)
    return ri, ci


def building_footprint(grid: np.ndarray, p: ClassifyParams) -> np.ndarray:
    """Cells of connected candidate areas of at least the minimum building area, grown by one cell."""
    lab, k = label(grid)
    area = np.bincount(lab.ravel(), minlength=k + 1) * p.voxel * p.voxel
    big = area >= p.building_min_area
    big[0] = False
    fp = big[lab]
    del lab
    pad = np.pad(fp, 1)  # one cell more: roof edges and corners mix roof and wall points
    h, w = fp.shape
    return np.logical_or.reduce([pad[1 + dy:h + 1 + dy, 1 + dx:w + 1 + dx]
                                 for dy in (-1, 0, 1) for dx in (-1, 0, 1)])


def _finish(t: _Parts, fp: np.ndarray | None, ri, ci, p: ClassifyParams) -> np.ndarray:
    n = len(t.hag)
    cls = np.ones(n, np.uint8)
    building = np.zeros(n, bool)
    if fp is not None:
        inside = (ri >= 0) & (ri < fp.shape[0]) & (ci >= 0) & (ci < fp.shape[1])
        on_fp = np.zeros(n, bool)
        on_fp[inside] = fp[ri[inside], ci[inside]]
        # walls below the minimum height and the edges of roofs belong to the building they stand in
        building = t.above & ~t.green & on_fp & (t.planar | (t.hag >= p.building_min_height))
    veg = t.above & ~building & (t.green | ~t.planar)
    cls[t.ground] = 2
    cls[veg & (t.hag < p.low_vegetation_max)] = 3
    cls[veg & (t.hag >= p.low_vegetation_max) & (t.hag < p.medium_vegetation_max)] = 4
    cls[veg & (t.hag >= p.medium_vegetation_max)] = 5
    cls[building] = 6
    cls[t.noise] = 7
    return cls


def classify_points(xyz: np.ndarray, rgb: np.ndarray | None, ground_z: np.ndarray,
                    params: ClassifyParams | None = None) -> np.ndarray:
    """ASPRS class codes (uint8) of the points; ``ground_z`` is the terrain height under each point."""
    p = params or ClassifyParams()
    xyz = np.asarray(xyz, np.float64)
    n = len(xyz)
    if n == 0:
        return np.ones(0, np.uint8)
    origin = xyz.min(axis=0)
    t = _parts(xyz, rgb, ground_z, p, origin)
    cand = t.candidates(p)
    fp = None
    ri, ci = _cells(xyz, origin, p.voxel)
    if cand.any():
        grid = np.zeros((ri.max() + 1, ci.max() + 1), bool)
        grid[ri[cand], ci[cand]] = True
        fp = building_footprint(grid, p)
    return _finish(t, fp, ri, ci, p)


def classify_cloud(source, ground_z, params: ClassifyParams | None = None, emit=None, workdir=None,
                   use_colour: bool = True) -> None:
    """Classify a :class:`~topolux.io.cloudsource.PointSource` that may be larger than the memory budget.

    ``ground_z(xyz)`` gives the terrain height under points; ``emit(xyz, rgb, cls)`` receives the
    result piece by piece. A cloud that fits the budget is classified at once. A larger one is
    sorted into square tiles on disk and classified tile by tile with a halo of two voxels (so
    each point sees its full neighbourhood) on a voxel grid fixed for the whole cloud; the
    building footprints are found on one grid for the whole cloud between two passes, so a
    building across tile edges is measured whole.
    """
    from topolux.core import memory
    from topolux.io.cloudsource import Buckets

    p = params or ClassifyParams()
    if source.fits(BYTES_PER_POINT):
        xyz, rgb = source.load()
        emit(xyz, rgb, classify_points(xyz, rgb if use_colour else None, ground_z(xyz), p))
        return
    lo, hi = source.bounds()
    if not np.isfinite(lo).all():
        return
    origin = lo
    halo = 2 * p.voxel
    area = max(float(np.prod(hi[:2] - lo[:2])), 1e-6)
    density = max(source.n / area, 1e-9)  # points per m2
    # a tile's 3 x 3 neighbourhood of points must fit one piece of the budget
    side = max(float(np.sqrt(memory.piece() / (9 * density * BYTES_PER_POINT))), 4 * halo, 8 * p.voxel)
    across = int(np.ceil((hi[0] - lo[0]) / side)) + 1
    down = int(np.ceil((hi[1] - lo[1]) / side)) + 1

    def key(xyz):
        tx = np.floor((xyz[:, 0] - lo[0]) / side).astype(np.int64)
        ty = np.floor((xyz[:, 1] - lo[1]) / side).astype(np.int64)
        ok = np.isfinite(xyz).all(axis=1) & (tx >= 0) & (tx < across) & (ty >= 0) & (ty < down)
        return np.where(ok, ty * across + tx, -1)

    ny = int((hi[1] - lo[1]) / p.voxel) + 1
    nx = int((hi[0] - lo[0]) / p.voxel) + 1

    def tile_points(buckets, tx, ty):
        near = [y * across + x for y in range(max(0, ty - 1), min(down, ty + 2))
                for x in range(max(0, tx - 1), min(across, tx + 2))]
        xyz, rgb = buckets.get(near)
        x0, y0 = lo[0] + tx * side, lo[1] + ty * side
        win = (xyz[:, 0] >= x0 - halo) & (xyz[:, 0] < x0 + side + halo) & \
              (xyz[:, 1] >= y0 - halo) & (xyz[:, 1] < y0 + side + halo)
        xyz = xyz[win]
        rgb = rgb[win] if rgb is not None else None
        core = (xyz[:, 0] >= x0) & (xyz[:, 0] < x0 + side) & (xyz[:, 1] >= y0) & (xyz[:, 1] < y0 + side)
        return xyz, rgb, core

    with Buckets(source, key, across * down, workdir=workdir, with_rgb=True) as buckets:
        grid = memory.array((ny, nx), bool)
        tiles = [(tx, ty) for ty in range(down) for tx in range(across)]
        for tx, ty in tiles:  # pass 1: building candidates on one grid
            xyz, rgb, core = tile_points(buckets, tx, ty)
            if not core.any():
                continue
            t = _parts(xyz, rgb if use_colour else None, ground_z(xyz), p, origin)
            cand = t.candidates(p) & core
            if cand.any():
                ri, ci = _cells(xyz[cand], origin, p.voxel)
                grid[np.minimum(ri, ny - 1), np.minimum(ci, nx - 1)] = True
        fp = building_footprint(np.asarray(grid), p) if grid.any() else None
        del grid
        for tx, ty in tiles:  # pass 2: classes with the whole footprints
            xyz, rgb, core = tile_points(buckets, tx, ty)
            if not core.any():
                continue
            t = _parts(xyz, rgb if use_colour else None, ground_z(xyz), p, origin)
            ri, ci = _cells(xyz, origin, p.voxel)
            cls = _finish(t, fp, ri, ci, p)
            emit(xyz[core], rgb[core] if rgb is not None else None, cls[core])


# working bytes per point while classifying (voxel keys, sums, features, masks)
BYTES_PER_POINT = 400

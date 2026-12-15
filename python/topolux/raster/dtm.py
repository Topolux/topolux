"""Ground filtering (SMRF) and digital terrain model.

Simple Morphological Filter after Pingel, Clarke and McBride (2013):

1. grid the lowest point of every cell and fill empty cells;
2. open the surface with growing windows; a cell that drops by more than
   ``slope * window`` at some step is an object (building, tree, car);
3. interpolate the terrain under the objects;
4. a point is ground when it lies within ``elevation_threshold +
   elevation_scaling * local slope`` of that terrain.

The DTM is the mean of the ground points per output cell, with the
interpolated terrain where no ground point falls.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np

from topolux import accel
from topolux.core import memory
from topolux.io.cloudsource import Buckets, PointSource
from topolux.raster.dsm import robust_bounds
from topolux.raster.grid import GridSpec, band_rows, resample_rows, sample_bilinear

log = logging.getLogger(__name__)


@dataclass
class SmrfParams:
    cell: float = 1.0  # filter cell size (m)
    slope: float = 0.15  # rise over run that terrain may have
    window: float = 18.0  # largest object to remove (m)
    elevation_threshold: float = 0.5  # m
    elevation_scaling: float = 1.25
    low_outlier: float = 5.0  # cells this much below their neighbourhood are noise (m); 0 disables


@dataclass
class SmrfResult:
    ground: np.ndarray       # bool per point (in memory or on disk)
    surface: np.ndarray      # interpolated terrain on the filter grid (float32)
    spec: GridSpec           # filter grid
    object_cells: np.ndarray  # bool, filter grid
    slope: np.ndarray | None = None  # terrain slope on the filter grid (float32)
    params: SmrfParams | None = None

    def is_ground(self, xyz: np.ndarray) -> np.ndarray:
        """Whether points lie within the elevation tolerance of the terrain."""
        p = self.params or SmrfParams()
        zt = sample_bilinear(self.surface, self.spec, xyz[:, 0], xyz[:, 1])
        sl = sample_bilinear(self.slope, self.spec, xyz[:, 0], xyz[:, 1])
        tol = p.elevation_threshold + p.elevation_scaling * np.nan_to_num(sl)
        return np.abs(xyz[:, 2] - zt) <= tol


def _fill(grid: np.ndarray) -> np.ndarray:
    """Fill every NaN cell from its neighbours (ring by ring), then the mean."""
    if not np.isnan(grid).any():
        return grid
    passes = int(max(grid.shape)) + 1
    out = accel.fill_nodata(grid, passes)
    if np.isnan(out).any():
        out = np.where(np.isnan(out), np.nanmean(out) if np.isfinite(out).any() else 0.0, out)
    return out.astype(np.float32)


def opening(grid: np.ndarray, radius: int) -> np.ndarray:
    return accel.minmax_filter(accel.minmax_filter(grid, radius, False), radius, True)


def smrf(points, params: SmrfParams | None = None, spec: GridSpec | None = None) -> SmrfResult:
    """Ground filter of an (N, 3) array or a :class:`~topolux.io.cloudsource.PointSource`.

    The cloud is read in pieces sized from the memory budget; only the filter
    grid (cells of at least ``params.cell``) and one flag per point are kept.
    """
    p = params or SmrfParams()
    src = points if isinstance(points, PointSource) else PointSource.from_arrays(points)
    if spec is None:
        xmin, ymin, xmax, ymax = robust_bounds(src)
        spec = GridSpec.from_bounds(xmin, ymin, xmax, ymax, p.cell)
    zmin = None
    for _, xyz, _ in src.chunks():
        z, _ = accel.rasterize(xyz, spec.x_left, spec.y_top, spec.res, spec.nrows, spec.ncols, "min")
        z = np.asarray(z, np.float32)
        zmin = z if zmin is None else np.fmin(zmin, z)
    if zmin is None:
        zmin = np.full((spec.nrows, spec.ncols), np.nan, np.float32)
    empty = np.isnan(zmin)
    if p.low_outlier > 0 and (~empty).any():
        # isolated low cells (multipath, matching blunders) would pin the terrain down
        filled = _fill(zmin)
        ref = accel.minmax_filter(filled, 1, True)
        neigh_min = accel.minmax_filter(np.where(empty, np.inf, zmin).astype(np.float32), 1, False)
        low = (~empty) & (ref - zmin > p.low_outlier) & (zmin <= neigh_min)
        zmin[low] = np.nan
        empty |= low
    last = _fill(zmin)
    objects = np.zeros(zmin.shape, bool)
    max_radius = max(1, int(math.ceil(p.window / spec.res)))
    for r in range(1, max_radius + 1):
        opened = opening(last, r)
        objects |= (last - opened) > p.slope * r * spec.res
        last = opened
    terrain = np.where(objects | empty, np.nan, zmin).astype(np.float32)
    if np.isnan(terrain).all():
        terrain = last.copy()
    surface = _fill(terrain)
    gy, gx = np.gradient(surface, spec.res)  # the filter grid is coarse; float32 is enough for a slope
    slope = np.hypot(gx, gy).astype(np.float32)
    res = SmrfResult(memory.array(src.n, bool), surface, spec, objects, slope, p)
    for a, xyz, _ in src.chunks():
        res.ground[a:a + len(xyz)] = res.is_ground(xyz)
    n_ground = int(np.count_nonzero(res.ground))
    log.info("SMRF: %d of %d points are ground (%.0f %%), %d object cells", n_ground, src.n,
             100.0 * n_ground / src.n if src.n else 0.0, objects.sum())
    return res


def build_dtm(points, out_spec: GridSpec, params: SmrfParams | None = None,
              coverage: np.ndarray | None = None, out: np.ndarray | None = None,
              workdir=None) -> tuple[np.ndarray, SmrfResult]:
    """DTM on ``out_spec`` (NaN outside ``coverage`` if given: a bool grid, or a height grid that is
    NaN where there is no surface) and the filter result.

    ``points`` is an (N, 3) array or a :class:`~topolux.io.cloudsource.PointSource`. The output
    grid is filled in bands of rows sized from the memory budget, the ground points sorted into
    those bands on disk when the cloud is larger than the budget; ``out`` (e.g. a memory-mapped
    grid from :func:`topolux.raster.tiles.create_grid`) receives it.
    """
    src = points if isinstance(points, PointSource) else PointSource.from_arrays(points)
    p = params or SmrfParams()
    # the filter grid covers the output grid so the terrain is defined everywhere in it
    fspec = GridSpec.from_bounds(out_spec.x_left, out_spec.y_top - out_spec.nrows * out_spec.res,
                                 out_spec.x_left + out_spec.ncols * out_spec.res, out_spec.y_top,
                                 max(p.cell, out_spec.res))
    res = smrf(src, p, fspec)
    if out is None:
        out = memory.array((out_spec.nrows, out_spec.ncols), np.float32)
    step = band_rows(out_spec.ncols)
    nbands = -(-out_spec.nrows // step)

    def band_of(xyz):
        rows = np.floor((out_spec.y_top - xyz[:, 1]) / out_spec.res).astype(np.int64)
        return np.where(res.is_ground(xyz) & (rows >= 0), rows // step, -1)

    with Buckets(src, band_of, nbands, workdir=workdir) as ground:
        for i, r0 in enumerate(range(0, out_spec.nrows, step)):
            r1 = min(out_spec.nrows, r0 + step)
            band = GridSpec(out_spec.x_left, out_spec.y_top - r0 * out_spec.res, out_spec.res, r1 - r0,
                            out_spec.ncols)
            base = resample_rows(res.surface, res.spec, out_spec, r0, r1)
            g, _ = ground.get([i])
            if len(g):
                mean, count = accel.rasterize(g, band.x_left, band.y_top, band.res, band.nrows, band.ncols, "mean")
                base = np.where(np.asarray(count) > 0, np.asarray(mean, np.float32), base)
            del g
            if coverage is not None:
                cov = np.asarray(coverage[r0:r1])
                base[~(np.isfinite(cov) if cov.dtype.kind == "f" else cov.astype(bool))] = np.nan
            out[r0:r1] = base
    return out, res

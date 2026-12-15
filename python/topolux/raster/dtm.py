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
    ground: np.ndarray       # bool per point
    surface: np.ndarray      # interpolated terrain on the filter grid (float32)
    spec: GridSpec           # filter grid
    object_cells: np.ndarray  # bool, filter grid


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


def smrf(xyz: np.ndarray, params: SmrfParams | None = None, spec: GridSpec | None = None) -> SmrfResult:
    p = params or SmrfParams()
    xyz = np.asarray(xyz, np.float64)
    if spec is None:
        xmin, ymin, xmax, ymax = robust_bounds(xyz)
        spec = GridSpec.from_bounds(xmin, ymin, xmax, ymax, p.cell)
    zmin, _ = accel.rasterize(xyz, spec.x_left, spec.y_top, spec.res, spec.nrows, spec.ncols, "min")
    zmin = np.asarray(zmin, np.float32)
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
    # ground points
    zt = sample_bilinear(surface, spec, xyz[:, 0], xyz[:, 1])
    gy, gx = np.gradient(surface.astype(np.float64), spec.res)
    slope_grid = np.hypot(gx, gy).astype(np.float32)
    sl = sample_bilinear(slope_grid, spec, xyz[:, 0], xyz[:, 1])
    tol = p.elevation_threshold + p.elevation_scaling * np.nan_to_num(sl)
    ground = np.abs(xyz[:, 2] - zt) <= tol
    log.info("SMRF: %d of %d points are ground (%.0f %%), %d object cells", ground.sum(), len(xyz),
             100.0 * ground.mean() if len(xyz) else 0.0, objects.sum())
    return SmrfResult(ground, surface, spec, objects)


def build_dtm(xyz: np.ndarray, out_spec: GridSpec, params: SmrfParams | None = None,
              coverage: np.ndarray | None = None, out: np.ndarray | None = None) -> tuple[np.ndarray, SmrfResult]:
    """DTM on ``out_spec`` (NaN outside ``coverage`` if given: a bool grid, or a height grid that is
    NaN where there is no surface) and the filter result.

    The output grid is filled in bands of rows, so a fine grid of hundreds of millions of cells
    needs only the memory of one band besides the grid itself; ``out`` (e.g. a memory-mapped grid
    from :func:`topolux.raster.tiles.create_grid`) receives it.
    """
    xyz = np.asarray(xyz, np.float64)
    p = params or SmrfParams()
    # the filter grid covers the output grid so the terrain is defined everywhere in it
    fspec = GridSpec.from_bounds(out_spec.x_left, out_spec.y_top - out_spec.nrows * out_spec.res,
                                 out_spec.x_left + out_spec.ncols * out_spec.res, out_spec.y_top,
                                 max(p.cell, out_spec.res))
    res = smrf(xyz, p, fspec)
    g = xyz[res.ground]
    if out is None:
        out = memory.array((out_spec.nrows, out_spec.ncols), np.float32)
    rows = np.floor((out_spec.y_top - g[:, 1]) / out_spec.res).astype(np.int64)
    order = np.argsort(rows, kind="stable")
    rows = rows[order]
    step = band_rows(out_spec.ncols)
    for r0 in range(0, out_spec.nrows, step):
        r1 = min(out_spec.nrows, r0 + step)
        a, b = np.searchsorted(rows, [r0, r1])
        band = GridSpec(out_spec.x_left, out_spec.y_top - r0 * out_spec.res, out_spec.res, r1 - r0, out_spec.ncols)
        base = resample_rows(res.surface, res.spec, out_spec, r0, r1)
        if b > a:
            mean, count = accel.rasterize(g[order[a:b]], band.x_left, band.y_top, band.res, band.nrows,
                                          band.ncols, "mean")
            base = np.where(np.asarray(count) > 0, np.asarray(mean, np.float32), base)
        if coverage is not None:
            cov = np.asarray(coverage[r0:r1])
            base[~(np.isfinite(cov) if cov.dtype.kind == "f" else cov.astype(bool))] = np.nan
        out[r0:r1] = base
    return out, res

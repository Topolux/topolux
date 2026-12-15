"""Cut and fill volumes inside polygons, against a base surface.

Everything here works in the project's absolute coordinates (easting,
northing, height). The measured surface is a DSM or DTM; the base is one of

* ``triangulated``: a surface through the polygon's vertices (heights from
  the measured surface, or from the polygon file with ``use_polygon_z``),
  the usual choice for a stockpile on uneven ground;
* ``lowest`` / ``mean``: a level plane at the lowest or mean height along
  the boundary;
* ``fixed``: a level plane at a given height;
* ``surface``: a second height model, e.g. the same site on another date.

Volumes are summed over the grid cells whose centres lie inside the
polygon: ``cut`` is material above the base, ``fill`` the space below it.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np

from topolux import accel
from topolux.core import memory
from topolux.raster.grid import GridSpec, resample_bilinear, sample_bilinear
from topolux.vector.model import Feature, polygon_area, ring_area

BASES = ("triangulated", "lowest", "mean", "fixed", "surface")

log = logging.getLogger(__name__)


@dataclass
class HeightSurface:
    """A height grid in absolute project coordinates.

    ``grid`` holds ``height - z_offset`` (a memory map is fine); ``spec`` is
    the grid in project coordinates.
    """

    grid: np.ndarray
    spec: GridSpec
    z_offset: float = 0.0
    name: str = "surface"

    @classmethod
    def from_grid(cls, path, offset, name: str = "surface") -> "HeightSurface":
        """A Topolux ``*_grid.npy`` (stored frame) and the reconstruction's frame offset."""
        from topolux.raster import tiles

        g, s = tiles.open_grid(path)
        spec = GridSpec(s.x_left + float(offset[0]), s.y_top + float(offset[1]), s.res, s.nrows, s.ncols)
        return cls(g, spec, float(offset[2]), name)

    @classmethod
    def from_geotiff(cls, path, name: str | None = None) -> "HeightSurface":
        """A single-band height GeoTIFF (a DSM or DTM from Topolux or another program)."""
        from topolux.raster.geotiff import GeoTiffReader

        r = GeoTiffReader(path)
        # windows are read when needed: a large raster is never loaded whole
        return cls(_TiffHeights(r), GridSpec(r.geo.x_left, r.geo.y_top, r.geo.res, r.rows, r.cols), 0.0,
                   name or str(path))

    def window(self, xmin, ymin, xmax, ymax, margin: int = 2) -> tuple[np.ndarray, GridSpec]:
        """Absolute heights (float64) of the cells covering the bounds, and their grid."""
        s = self.spec
        r0, r1, c0, c1 = s.window(xmin, ymin, xmax, ymax)
        r0, c0 = max(0, r0 - margin), max(0, c0 - margin)
        r1, c1 = min(s.nrows, r1 + margin), min(s.ncols, c1 + margin)
        if r1 <= r0 or c1 <= c0:
            raise ValueError(f"the polygon lies outside the {self.name}")
        spec = GridSpec(s.x_left + c0 * s.res, s.y_top - r0 * s.res, s.res, r1 - r0, c1 - c0)
        k = coarsen_for(spec.nrows * spec.ncols)
        if k == 1:
            return np.asarray(self.grid[r0:r1, c0:c1], np.float64) + self.z_offset, spec
        # too many cells for the memory budget: k x k block means, read in bands of rows
        from topolux.raster.contours import block_mean

        log.warning("%s: %d x %d cells do not fit the memory budget; working on %.3f m cells",
                    self.name, spec.nrows, spec.ncols, s.res * k)
        band = max(1, memory.rows_for((c1 - c0) * 16) // k) * k
        parts = [block_mean(np.asarray(self.grid[b:min(r1, b + band), c0:c1], np.float32), k)
                 for b in range(r0, r1, band)]
        sub = np.concatenate(parts).astype(np.float64) + self.z_offset
        return sub, GridSpec(spec.x_left, spec.y_top, s.res * k, sub.shape[0], sub.shape[1])


# working bytes per cell of a volume window: heights, base, mask, fills and differences
VOLUME_BYTES_PER_CELL = 80


def coarsen_for(cells: int, bytes_per_cell: float = VOLUME_BYTES_PER_CELL, share: float = 0.5) -> int:
    """Block size that brings ``cells`` within ``share`` of the memory budget (1 when they fit)."""
    k = 1
    while cells / (k * k) * bytes_per_cell > memory.piece(share):
        k += 1
    return k


class _TiffHeights:
    """Read-only 2D view of band 1 of a GeoTIFF: ``view[r0:r1, c0:c1]`` reads only that window."""

    def __init__(self, reader):
        self.reader = reader
        self.shape = (reader.rows, reader.cols)
        self.ndim = 2

    def __getitem__(self, key):
        rs, cs = key
        r0, r1, _ = rs.indices(self.shape[0])
        c0, c1, _ = cs.indices(self.shape[1])
        a = self.reader.read(r0, c0, max(r1 - r0, 0), max(c1 - c0, 0))[..., 0].astype(np.float32)
        if self.reader.geo.nodata is not None:
            a[a == self.reader.geo.nodata] = np.nan
        a[a <= -9998] = np.nan
        return a


def triangulate(ring: np.ndarray) -> np.ndarray:
    """Ear-clipping triangulation of a simple polygon ring; (n - 2, 3) vertex indices."""
    pts = np.asarray(ring, np.float64)[:, :2]
    idx = list(range(len(pts)))
    if ring_area(pts) < 0:
        idx.reverse()
    scale = max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])), 1e-12)
    eps = 1e-14 * scale * scale
    tris = []

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    while len(idx) > 3:
        m = len(idx)
        clipped = False
        for i in range(m):
            a, b, c = idx[i - 1], idx[i], idx[(i + 1) % m]
            cr = cross(pts[a], pts[b], pts[c])
            if abs(cr) <= eps:  # collinear vertex: drop it, no triangle
                idx.pop(i)
                clipped = True
                break
            if cr < 0:  # reflex
                continue
            others = [j for j in idx if j not in (a, b, c)]
            if others:
                p = pts[others]
                d1 = (pts[b, 0] - pts[a, 0]) * (p[:, 1] - pts[a, 1]) - (pts[b, 1] - pts[a, 1]) * (p[:, 0] - pts[a, 0])
                d2 = (pts[c, 0] - pts[b, 0]) * (p[:, 1] - pts[b, 1]) - (pts[c, 1] - pts[b, 1]) * (p[:, 0] - pts[b, 0])
                d3 = (pts[a, 0] - pts[c, 0]) * (p[:, 1] - pts[c, 1]) - (pts[a, 1] - pts[c, 1]) * (p[:, 0] - pts[c, 0])
                if np.any((d1 >= -eps) & (d2 >= -eps) & (d3 >= -eps)):
                    continue
            tris.append((a, b, c))
            idx.pop(i)
            clipped = True
            break
        if not clipped:  # self-intersecting ring: clip the flattest corner and go on
            m = len(idx)
            i = int(np.argmin([abs(cross(pts[idx[k - 1]], pts[idx[k]], pts[idx[(k + 1) % m]])) for k in range(m)]))
            tris.append((idx[i - 1], idx[i], idx[(i + 1) % m]))
            idx.pop(i)
    if len(idx) == 3 and abs(cross(*pts[idx])) > eps:
        tris.append(tuple(idx))
    return np.asarray(tris, np.int64).reshape(-1, 3)


def rasterize_triangles(xyz: np.ndarray, tris: np.ndarray, spec: GridSpec) -> np.ndarray:
    """Heights of the triangulated surface at the cell centres of ``spec`` (NaN outside)."""
    out = memory.array((spec.nrows, spec.ncols), np.float64, fill=np.nan)
    xs, ys = spec.cell_centers()
    for t in tris:
        p = xyz[t]
        x0, x1 = p[:, 0].min(), p[:, 0].max()
        y0, y1 = p[:, 1].min(), p[:, 1].max()
        r0, r1, c0, c1 = spec.window(x0, y0, x1, y1)
        if r1 <= r0 or c1 <= c0:
            continue
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = p
        det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(det) < 1e-18:
            continue
        step = memory.rows_for((c1 - c0) * 80)  # a large triangle is filled in bands of rows
        for b0 in range(r0, r1, step):
            b1 = min(r1, b0 + step)
            X, Y = np.meshgrid(xs[c0:c1], ys[b0:b1])
            w1 = ((by - cy) * (X - cx) + (cx - bx) * (Y - cy)) / det
            w2 = ((cy - ay) * (X - cx) + (ax - cx) * (Y - cy)) / det
            w3 = 1.0 - w1 - w2
            tol = -1e-9
            inside = (w1 >= tol) & (w2 >= tol) & (w3 >= tol)
            block = out[b0:b1, c0:c1]
            take = inside & np.isnan(block)
            block[take] = (w1 * az + w2 * bz + w3 * cz)[take]
    return out


def densify(ring: np.ndarray, step: float) -> np.ndarray:
    """Points along a closed ring at most ``step`` apart."""
    a = np.asarray(ring, np.float64)[:, :2]
    b = np.roll(a, -1, axis=0)
    out = []
    for p, q in zip(a, b, strict=True):
        n = max(1, int(math.ceil(np.hypot(*(q - p)) / step)))
        t = np.arange(n)[:, None] / n
        out.append(p + t * (q - p))
    return np.concatenate(out)


def _sample(grid: np.ndarray, spec: GridSpec, x, y) -> np.ndarray:
    """Bilinear heights, with points beyond the grid's edge taken at the edge."""
    x = np.clip(x, spec.x_left + 0.5 * spec.res, spec.x_left + (spec.ncols - 0.5) * spec.res)
    y = np.clip(y, spec.y_top - (spec.nrows - 0.5) * spec.res, spec.y_top - 0.5 * spec.res)
    return sample_bilinear(grid, spec, x, y)


def _fill(sub: np.ndarray) -> np.ndarray:
    if not np.isnan(sub).any():
        return sub
    if not np.isfinite(sub).any():
        raise ValueError("the surface has no data inside the polygon")
    return accel.fill_nodata(sub.astype(np.float32), max(sub.shape) + 1).astype(np.float64)


def polygon_volume(surface: HeightSurface, polygon: Feature, base: str = "triangulated", *,
                   base_z: float | None = None, base_surface: HeightSurface | None = None,
                   use_polygon_z: bool = False, sigma: float | None = None) -> dict:
    """Cut, fill and net volume of ``surface`` above ``base`` inside one polygon.

    ``polygon`` is in the project's coordinates (outer ring first, then holes).
    ``sigma`` is the height accuracy of one surface (m), by default its cell
    size; the uncertainty is ``sigma x area`` (``x sqrt(2)`` for two surfaces),
    a bound for a systematic height error over the whole polygon.
    """
    if polygon.kind != "Polygon":
        raise ValueError("volume needs a polygon")
    if base not in BASES:
        raise ValueError(f"unknown base {base!r} (use {', '.join(BASES)})")
    outer = polygon.parts[0]
    x0, y0, x1, y1 = polygon.bounds()
    sub, spec = surface.window(x0, y0, x1, y1)
    rings = [p[:, :2] for p in polygon.parts]
    offsets = np.concatenate([[0], np.cumsum([len(r) for r in rings])]).astype(np.int64)
    mask = accel.polygon_mask(np.concatenate(rings), offsets, spec.x_left, spec.y_top, spec.res,
                              spec.nrows, spec.ncols).astype(bool)
    if not mask.any():
        raise ValueError("the polygon is smaller than one grid cell")
    void = mask & np.isnan(sub)
    filled = _fill(sub)
    has_z = use_polygon_z and outer.shape[1] >= 3

    def boundary_heights():
        if has_z:
            return np.concatenate([p[:, 2] for p in polygon.parts])
        pts = np.concatenate([densify(p, spec.res) for p in polygon.parts])
        z = _sample(filled, spec, pts[:, 0], pts[:, 1])
        return z[np.isfinite(z)]

    level = None
    if base == "triangulated":
        z = outer[:, 2] if has_z else _sample(filled, spec, outer[:, 0], outer[:, 1])
        if not np.isfinite(z).all():
            raise ValueError("a polygon vertex has no height")
        base_grid = rasterize_triangles(np.column_stack([outer[:, :2], z]), triangulate(outer), spec)
        if np.isnan(base_grid[mask]).any():  # cells on the very edge of the triangles
            base_grid = np.where(mask, _fill(np.where(mask, base_grid, np.nan)), base_grid)
    elif base in ("lowest", "mean"):
        bz = boundary_heights()
        level = float(bz.min() if base == "lowest" else bz.mean())
        base_grid = np.full(sub.shape, level)
    elif base == "fixed":
        if base_z is None:
            raise ValueError("base 'fixed' needs a height (base_z)")
        level = float(base_z)
        base_grid = np.full(sub.shape, level)
    else:
        if base_surface is None:
            raise ValueError("base 'surface' needs a second height model")
        b, bspec = base_surface.window(x0, y0, x1, y1, margin=3)
        base_grid = resample_bilinear(b, bspec, spec).astype(np.float64)
        if np.isnan(base_grid[mask]).any():
            missing = mask & np.isnan(base_grid)
            if missing.sum() > 0.5 * mask.sum():
                raise ValueError("the base surface has no data over most of the polygon")
            void |= missing
            base_grid = _fill(base_grid)

    cell_area = spec.res * spec.res
    diff = (filled - base_grid)[mask]
    cut = float(diff[diff > 0].sum() * cell_area)
    fill = float(-diff[diff < 0].sum() * cell_area)
    area = polygon_area(polygon)
    sig = float(sigma) if sigma is not None else spec.res
    two = base == "surface"
    return {
        "base": base,
        "base_height_m": level,
        "area_m2": area,
        "cells": int(mask.sum()),
        "cell_m": spec.res,
        "cut_m3": cut,
        "fill_m3": fill,
        "net_m3": cut - fill,
        "void_area_m2": float(void.sum() * cell_area),
        "uncertainty_m3": sig * (math.sqrt(2) if two else 1.0) * float(mask.sum()) * cell_area,
    }

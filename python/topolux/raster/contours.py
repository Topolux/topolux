"""Contour lines from a height grid (DTM or DSM)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from topolux import accel
from topolux.core import memory
from topolux.raster.grid import GridSpec
from topolux.raster.tiles import grid_stats
from topolux.vector.model import Feature, Layer

_NICE = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0)
MAX_AUTO_LEVELS = 40


@dataclass
class ContourParams:
    interval: float = 0.0      # height step in metres, 0 = from the height range
    major_every: int = 5       # every n-th line is a major (index) contour
    resolution: float = 0.0    # cell size the lines are traced on, 0 = max(grid cell, interval)
    smooth: int = 0            # Chaikin corner-cutting passes (moves the lines slightly)
    min_length: float = 0.0    # drop lines shorter than this in metres, 0 = 5 cells


def auto_interval(zmin: float, zmax: float, max_levels: int = MAX_AUTO_LEVELS) -> float:
    """Smallest round interval giving at most ``max_levels`` contour levels."""
    span = max(float(zmax) - float(zmin), 0.0)
    for step in _NICE:
        if span / step <= max_levels:
            return step
    return 10.0 ** math.ceil(math.log10(span / max_levels))


def block_mean(grid: np.ndarray, k: int) -> np.ndarray:
    """Mean of k x k blocks; a block with fewer than half valid cells is no data.

    ``grid`` may be a memory map: it is read in bands of block rows sized from the memory budget.
    """
    nr, nc = grid.shape
    if k <= 1:
        return np.asarray(grid, np.float32)
    br, bc = math.ceil(nr / k), math.ceil(nc / k)
    out = np.empty((br, bc), np.float32)
    step = memory.rows_for(bc * k * k * 16)  # block rows per band: the band, its mask and sums
    for b0 in range(0, br, step):
        b1 = min(br, b0 + step)
        r0, r1 = b0 * k, min(nr, b1 * k)
        pad = np.full(((b1 - b0) * k, bc * k), np.nan, np.float32)
        pad[:r1 - r0, :nc] = grid[r0:r1]
        blocks = pad.reshape(b1 - b0, k, bc, k)
        valid = np.isfinite(blocks)
        count = valid.sum(axis=(1, 3))
        total = np.where(valid, blocks, 0.0).sum(axis=(1, 3), dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            band = total / count
        band[count * 2 < k * k] = np.nan
        out[b0:b1] = band
    return out


def chaikin(xy: np.ndarray, closed: bool, passes: int) -> np.ndarray:
    """Chaikin corner cutting; open lines keep their end points."""
    for _ in range(passes):
        if len(xy) < 3:
            return xy
        if closed:
            p = xy[:-1]
            q = np.roll(p, -1, axis=0)
            new = np.empty((2 * len(p), xy.shape[1]))
            new[0::2] = 0.75 * p + 0.25 * q
            new[1::2] = 0.25 * p + 0.75 * q
            xy = np.vstack([new, new[:1]])
        else:
            p, q = xy[:-1], xy[1:]
            new = np.empty((2 * len(p), xy.shape[1]))
            new[0::2] = 0.75 * p + 0.25 * q
            new[1::2] = 0.25 * p + 0.75 * q
            xy = np.vstack([xy[:1], new[1:-1], xy[-1:]])
    return xy


def contour_levels(zmin: float, zmax: float, interval: float) -> np.ndarray:
    """Multiples of ``interval`` inside [zmin, zmax] (absolute heights)."""
    k0, k1 = math.ceil(zmin / interval - 1e-9), math.floor(zmax / interval + 1e-9)
    return np.arange(k0, k1 + 1, dtype=np.float64) * interval


def build_contours(grid: np.ndarray, spec: GridSpec, params: ContourParams | None = None,
                   z_offset: float = 0.0, xy_offset=(0.0, 0.0), crs: str | None = None,
                   name: str = "contours") -> tuple[Layer, dict]:
    """Contour lines of ``grid`` as a layer of 3D lines in the project's coordinates.

    ``grid`` holds stored heights (absolute minus ``z_offset``); output
    coordinates are ``stored + offset``. Each line has the fields
    ``elevation`` and ``type`` ("major" or "minor"). Lines keep higher ground
    on their right when seen from above.
    """
    p = params or ContourParams()
    g = grid  # may be a memory map: read in bands
    st = grid_stats(g)
    if not st["valid"]:
        return Layer(name, crs=crs, fields={"elevation": "REAL", "type": "TEXT"}), {"lines": 0}
    zmin, zmax = st["min"] + z_offset, st["max"] + z_offset
    interval = p.interval if p.interval > 0 else auto_interval(zmin, zmax)
    res = p.resolution if p.resolution > 0 else max(spec.res, interval)
    k = max(1, int(round(res / spec.res)))
    work = block_mean(g, k)
    cell = spec.res * k
    levels = contour_levels(zmin, zmax, interval)
    lvl_idx, closed, offsets, pts = accel.contour_lines(work, levels - z_offset)
    min_len = p.min_length if p.min_length > 0 else 5 * cell
    every = max(1, int(p.major_every))
    feats = []
    for i in range(len(lvl_idx)):
        node = pts[offsets[i]:offsets[i + 1]]
        x = spec.x_left + (node[:, 0] + 0.5) * cell + xy_offset[0]
        y = spec.y_top - (node[:, 1] + 0.5) * cell + xy_offset[1]
        line = np.column_stack([x, y])
        if p.smooth > 0:
            line = chaikin(line, bool(closed[i]), int(p.smooth))
        if np.hypot(*np.diff(line, axis=0).T).sum() < min_len:
            continue
        z = float(levels[lvl_idx[i]])
        k_level = int(round(z / interval))
        kind = "major" if k_level % every == 0 else "minor"
        feats.append(Feature("LineString", [np.column_stack([line, np.full(len(line), z)])],
                             {"elevation": z, "type": kind}))
    layer = Layer(name, feats, crs=crs, fields={"elevation": "REAL", "type": "TEXT"})
    info = {"lines": len(feats), "interval_m": interval, "cell_m": cell, "levels": int(len(levels)),
            "major_lines": sum(f.props["type"] == "major" for f in feats)}
    return layer, info


def draw_lines(rgba: np.ndarray, layer: Layer, spec: GridSpec, step: int, xy_offset=(0.0, 0.0)) -> np.ndarray:
    """Draw contour lines onto a preview image whose pixels are ``step`` grid cells."""
    from PIL import Image, ImageDraw

    img = Image.fromarray(np.ascontiguousarray(rgba))
    draw = ImageDraw.Draw(img)
    px = spec.res * step
    for f in layer.features:
        c = f.parts[0]
        u = (c[:, 0] - xy_offset[0] - spec.x_left) / px
        v = (spec.y_top - (c[:, 1] - xy_offset[1])) / px
        major = f.props.get("type") == "major"
        draw.line(list(zip(u.tolist(), v.tolist(), strict=True)),
                  fill=(40, 25, 10, 255) if major else (70, 50, 30, 200), width=2 if major else 1)
    return np.asarray(img)

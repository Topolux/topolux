"""The area that maps, surface and terrain models cover when no processing area is drawn.

A point cloud can reach far beyond the surveyed area: oblique and ground photos
also see the horizon, and dense matching leaves scattered points kilometres
away. A grid over all of them would be mostly empty and can be too large to
build. By default the products cover where the photos were taken from: the
outline of the camera positions, widened by the height of the cameras above
the ground (and by part of the block's own size), which holds everything the
photos show at a usable resolution. Inside that outline the bounds are cut
further to where the points are dense.
"""

from __future__ import annotations

import logging
import math

import numpy as np

from topolux.vector.boundary import Boundary

log = logging.getLogger(__name__)

CIRCLE = 16  # vertices of the round corners of the widened outline
MIN_WIDEN = 10.0  # m (or stored units in a local frame): never less around the cameras


def _hull(xy: np.ndarray) -> np.ndarray:
    """Convex hull (counter-clockwise, no repeated first point) of 2D points."""
    pts = np.unique(np.asarray(xy, np.float64), axis=0)
    if len(pts) < 3:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def half(seq):
        out: list = []
        for p in seq:
            while len(out) >= 2:
                (ax, ay), (bx, by) = out[-2], out[-1]
                if (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax) > 0:
                    break
                out.pop()
            out.append(tuple(p))
        return out

    lower, upper = half(pts), half(pts[::-1])
    return np.asarray(lower[:-1] + upper[:-1], np.float64)


def widened_outline(xy: np.ndarray, distance: float) -> np.ndarray:
    """Convex outline of ``xy`` widened by ``distance`` on every side (closed ring)."""
    a = np.linspace(0, 2 * math.pi, CIRCLE, endpoint=False)
    circle = np.c_[np.cos(a), np.sin(a)] * distance
    pts = (np.asarray(xy, np.float64)[:, None, :] + circle[None]).reshape(-1, 2)
    ring = _hull(pts)
    return np.vstack([ring, ring[:1]])


REACH_Q = 95.0  # percentile of the tie point distances from the nearest camera that the area holds


def _reach(points: np.ndarray, cams_xy: np.ndarray, samples: int = 20_000, chunk: int = 2_000) -> float:
    """``REACH_Q`` percentile of the horizontal distance from tie points to their nearest camera."""
    if len(points) == 0:
        return 0.0
    pts = points[np.isfinite(points).all(axis=1)][:, :2]
    if len(pts) == 0:
        return 0.0
    if len(pts) > samples:
        pts = pts[np.linspace(0, len(pts) - 1, samples).astype(np.int64)]
    cams = cams_xy
    if len(cams) > 2_000:
        cams = cams[np.linspace(0, len(cams) - 1, 2_000).astype(np.int64)]
    near = np.empty(len(pts))
    for i in range(0, len(pts), chunk):
        d = pts[i:i + chunk, None, :] - cams[None]
        near[i:i + chunk] = np.sqrt((d * d).sum(axis=2).min(axis=1))
    return float(np.percentile(near, REACH_Q))


def photo_area(recon, ground_z: float | None = None) -> tuple[Boundary, dict] | None:
    """The outline of the camera positions widened by their height above the ground.

    Returns the area and a summary (``widen``, ``height``), or None with fewer
    than three oriented photos.
    """
    if len(recon.poses) < 3:
        return None
    c = np.array([p.center for p in recon.poses.values()], np.float64)
    c = c[np.isfinite(c).all(axis=1)]
    if len(c) < 3:
        return None
    if ground_z is None:
        pts = np.asarray(recon.points, np.float64)
        pts = pts[np.isfinite(pts).all(axis=1)] if len(pts) else pts
        ground_z = float(np.median(pts[:, 2])) if len(pts) else float(np.min(c[:, 2]))
    height = float(np.median(np.maximum(c[:, 2] - ground_z, 0.0)))
    span = float(np.hypot(*(c[:, :2].max(axis=0) - c[:, :2].min(axis=0))))
    # nadir and oblique photos see about their height out from below the camera; photos taken
    # from the ground look across the block, so part of its size is added as well
    widen = max(1.5 * height, 0.25 * span, MIN_WIDEN)
    # and at least as far as most tie points lie from the nearest camera (e.g. a facade
    # photographed from across the street); the far tail of the distances is left out
    reach = _reach(np.asarray(recon.points, np.float64), c[:, :2])
    widen = max(widen, reach)
    ring = widened_outline(c[:, :2], widen)
    return Boundary(ring, np.array([0, len(ring)], np.int64)), {"widen": widen, "height": height}


def dense_bounds(xyz: np.ndarray, bounds, cells: int = 128, fraction: float = 0.02, passes: int = 3):
    """``bounds`` cut to the cells of a coarse ``cells`` x ``cells`` grid that hold at least
    ``fraction`` of the density a typical point sees (the count-weighted median cell count):
    scattered points at the edges are left out. When the box shrinks a lot it is gridded again,
    finer, up to ``passes`` times."""
    xyz = np.asarray(xyz)
    for _ in range(passes):
        x0, y0, x1, y1 = bounds
        if len(xyz) == 0 or x1 <= x0 or y1 <= y0:
            return bounds
        h, xe, ye = np.histogram2d(xyz[:, 0], xyz[:, 1], bins=cells, range=[[x0, x1], [y0, y1]])
        counts = np.sort(h[h > 0])
        if len(counts) == 0:
            return bounds
        weight = np.cumsum(counts)
        typical = float(counts[np.searchsorted(weight, weight[-1] / 2)])
        keep = h >= max(1.0, fraction * typical)
        ix = np.flatnonzero(keep.any(axis=1))
        iy = np.flatnonzero(keep.any(axis=0))
        new = float(xe[ix[0]]), float(ye[iy[0]]), float(xe[ix[-1] + 1]), float(ye[iy[-1] + 1])
        shrink = ((new[2] - new[0]) * (new[3] - new[1])) / ((x1 - x0) * (y1 - y0))
        bounds = new
        if shrink > 0.25:
            break
    return bounds

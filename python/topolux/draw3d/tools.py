"""Building completion tools: right angles, parallel edges, rectangles, shared walls, heights.

All functions take and return vertices as arrays ``(n, 2)`` or ``(n, 3)``;
a third column (height) is carried along where it exists. Polygons are
open rings (the first vertex is not repeated at the end).
"""

from __future__ import annotations

import math

import numpy as np


def _arr(points) -> np.ndarray:
    p = np.asarray(points, np.float64)
    return p.reshape(-1, p.shape[-1]) if p.ndim > 1 else p.reshape(1, -1)


def lock_right_angle(prev, corner, point) -> np.ndarray:
    """``point`` moved so that the angle prev-corner-point is 90 degrees (in plan); its height stays."""
    a, c, p = (np.asarray(v, np.float64) for v in (prev, corner, point))
    d = c[:2] - a[:2]
    ln = np.hypot(*d)
    if ln == 0:
        return p.copy()
    n = np.array([-d[1], d[0]]) / ln
    out = p.copy()
    out[:2] = c[:2] + n * float(n @ (p[:2] - c[:2]))
    return out


def lock_parallel(start, point, direction) -> np.ndarray:
    """``point`` moved onto the line through ``start`` along ``direction`` (in plan)."""
    s, p = np.asarray(start, np.float64), np.asarray(point, np.float64)
    d = np.asarray(direction, np.float64)[:2]
    ln = np.hypot(*d)
    if ln == 0:
        return p.copy()
    d = d / ln
    out = p.copy()
    out[:2] = s[:2] + d * float(d @ (p[:2] - s[:2]))
    return out


def rectangle(p1, p2, width: float) -> np.ndarray:
    """Rectangle on the edge p1-p2, ``width`` metres to its left (negative: to its right)."""
    a, b = np.asarray(p1, np.float64), np.asarray(p2, np.float64)
    d = b[:2] - a[:2]
    ln = np.hypot(*d)
    if ln == 0:
        raise ValueError("the two corners of the rectangle are the same point")
    n = np.array([-d[1], d[0]]) / ln * float(width)
    c, e = b.copy(), a.copy()
    c[:2] += n
    e[:2] += n
    return np.stack([a, b, c, e])


def rectangle_through(p1, p2, p3) -> np.ndarray:
    """Rectangle on the edge p1-p2 whose opposite edge passes through p3."""
    a, b, c = (np.asarray(v, np.float64) for v in (p1, p2, p3))
    d = b[:2] - a[:2]
    ln = np.hypot(*d)
    if ln == 0:
        raise ValueError("the two corners of the rectangle are the same point")
    w = float((d[0] * (c[1] - a[1]) - d[1] * (c[0] - a[0])) / ln)
    r = rectangle(a, b, w)
    if len(c) >= 3 and r.shape[1] >= 3:
        r[2:, 2] = c[2]
    return r


def main_direction(ring) -> float:
    """Dominant edge direction of a ring (radians, 0 to pi/2): length-weighted mean of 4 x angle."""
    r = _arr(ring)[:, :2]
    e = np.roll(r, -1, axis=0) - r
    ln = np.hypot(e[:, 0], e[:, 1])
    a = np.arctan2(e[:, 1], e[:, 0])
    s, c = (ln * np.sin(4 * a)).sum(), (ln * np.cos(4 * a)).sum()
    return (math.atan2(s, c) / 4.0) % (math.pi / 2)


def _intersect(p, d, q, e):
    den = d[0] * e[1] - d[1] * e[0]
    if abs(den) < 1e-12:
        return None
    t = ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / den
    return p + t * d


def square(ring, tolerance: float = 15.0, direction: float | None = None) -> np.ndarray:
    """Right-angle lock for a whole polygon: edges within ``tolerance`` degrees of the main
    direction (or of ``direction``, radians) or of its perpendicular are turned onto it.

    Each turned edge keeps its middle point; new corners are where the
    neighbouring edges meet. Corners between two parallel edges are dropped.
    Heights of the corners are taken from the nearest original corner.
    """
    r = _arr(ring)
    n = len(r)
    if n < 3:
        return r.copy()
    th = main_direction(r) if direction is None else float(direction) % (math.pi / 2)
    xy = r[:, :2]
    e = np.roll(xy, -1, axis=0) - xy
    mids = xy + 0.5 * e
    dirs = []
    for k in range(n):
        a = math.atan2(e[k, 1], e[k, 0])
        q = round((a - th) / (math.pi / 2))
        if abs(a - th - q * math.pi / 2) <= math.radians(tolerance):
            a = th + q * math.pi / 2
        dirs.append(np.array([math.cos(a), math.sin(a)]))
    out = []
    for k in range(n):  # corner k is where edge k-1 meets edge k
        p = _intersect(mids[k - 1], dirs[k - 1], mids[k], dirs[k])
        if p is None:  # parallel neighbours: no corner here
            continue
        out.append(p)
    out = np.array(out).reshape(-1, 2)
    if r.shape[1] >= 3:
        near = np.argmin(((out[:, None, :] - xy[None]) ** 2).sum(axis=2), axis=1)
        out = np.c_[out, r[near, 2:]]
    return out


def share_walls(ring, others, tolerance: float) -> np.ndarray:
    """Corners of ``ring`` within ``tolerance`` (in plan) of a corner of ``others`` take that corner,
    otherwise of an edge of ``others`` move onto that edge: neighbouring buildings get one common wall.

    ``others`` is a list of rings (vertices ``(n, 2+)``)."""
    r = _arr(ring).copy()
    rings = [_arr(o)[:, :2] for o in others if len(_arr(o))]
    for i, p in enumerate(r):
        corner = edge = None
        for o in rings:
            d = np.hypot(*(o - p[:2]).T)
            j = int(np.argmin(d))
            if d[j] <= tolerance and (corner is None or d[j] < corner[0]):
                corner = (float(d[j]), o[j])
            if len(o) < 2:
                continue
            a, b = o, np.roll(o, -1, axis=0)
            ab = b - a
            ll = (ab ** 2).sum(axis=1)
            t = np.clip(((p[:2] - a) * ab).sum(axis=1) / np.where(ll > 0, ll, 1), 0, 1)
            q = a + t[:, None] * ab
            dq = np.hypot(*(q - p[:2]).T)
            j = int(np.argmin(dq))
            if dq[j] <= tolerance and (edge is None or dq[j] < edge[0]):
                edge = (float(dq[j]), q[j])
        best = corner or edge
        if best is not None:
            r[i, :2] = best[1]
    return r


def set_heights(vertices, surface) -> np.ndarray:
    """Vertices with the height of a :class:`topolux.raster.volume.HeightSurface` (DSM or DTM)."""
    from topolux.measure.geometry import heights

    v = _arr(vertices)
    z = heights(surface, v[:, 0], v[:, 1])
    return np.c_[v[:, :2], z]


def footprint(roof_ring, surface) -> np.ndarray:
    """A roof outline dropped to the ground: same corners in plan, heights from ``surface`` (a DTM)."""
    return set_heights(roof_ring, surface)

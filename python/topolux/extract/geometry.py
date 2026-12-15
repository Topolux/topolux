"""Polygon helpers for building outlines: simplification, right angles, clipping, triangles.

Rings are open arrays ``(n, 2)`` or ``(n, 3)`` (the first vertex is not
repeated). Outlines have a few dozen vertices, so plain NumPy is enough here.
"""

from __future__ import annotations

import math

import numpy as np


def signed_area(ring) -> float:
    r = np.asarray(ring, np.float64)[:, :2]
    x, y = r[:, 0], r[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def ccw(ring) -> np.ndarray:
    """The ring turned counter-clockwise (in plan)."""
    r = np.asarray(ring, np.float64)
    return r[::-1].copy() if signed_area(r) < 0 else r.copy()


def _dp(pts: np.ndarray, tol: float) -> list[int]:
    """Douglas-Peucker on an open polyline; indices kept."""
    keep = [0, len(pts) - 1]
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        d = pts[b] - pts[a]
        ln = math.hypot(d[0], d[1])
        seg = pts[a + 1:b] - pts[a]
        if ln == 0:
            dist = np.hypot(seg[:, 0], seg[:, 1])
        else:
            dist = np.abs(seg[:, 0] * d[1] - seg[:, 1] * d[0]) / ln
        k = int(np.argmax(dist))
        if dist[k] > tol:
            m = a + 1 + k
            keep.append(m)
            stack += [(a, m), (m, b)]
    return sorted(set(keep))


def simplify(ring, tol: float) -> np.ndarray:
    """Douglas-Peucker for a closed ring: split at the two vertices farthest apart."""
    r = np.asarray(ring, np.float64)
    if len(r) <= 4:
        return r.copy()
    xy = r[:, :2]
    i = 0
    j = int(np.argmax(((xy - xy[i]) ** 2).sum(axis=1)))
    i = int(np.argmax(((xy - xy[j]) ** 2).sum(axis=1)))
    rolled = np.roll(r, -i, axis=0)
    j = (j - i) % len(r)
    first = _dp(rolled[: j + 1, :2], tol)
    second = [j + k for k in _dp(np.vstack([rolled[j:, :2], rolled[:1, :2]]), tol)]
    idx = sorted({k % len(r) for k in first + second})
    return rolled[idx]


def drop_collinear(ring, angle_deg: float = 5.0) -> np.ndarray:
    """Vertices where the outline turns by less than ``angle_deg`` are removed."""
    r = np.asarray(ring, np.float64)
    changed = True
    while changed and len(r) > 3:
        changed = False
        xy = r[:, :2]
        a = xy - np.roll(xy, 1, axis=0)
        b = np.roll(xy, -1, axis=0) - xy
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        dot = (a * b).sum(axis=1)
        turn = np.degrees(np.abs(np.arctan2(cross, dot)))
        k = int(np.argmin(turn))
        if turn[k] < angle_deg:
            r = np.delete(r, k, axis=0)
            changed = True
    return r


def regularize(ring, tolerance: float = 20.0, min_edge: float = 0.0, direction: float | None = None) -> np.ndarray:
    """Right angles: edges near the main direction or its perpendicular are turned onto it
    (see :func:`topolux.draw3d.tools.square`); edges shorter than ``min_edge`` are merged away."""
    from topolux.draw3d.tools import main_direction, square

    r = np.asarray(ring, np.float64)
    th = main_direction(r) if direction is None else direction
    for _ in range(len(r)):
        if len(r) < 4:
            return r
        out = square(r, tolerance, th)
        out = drop_collinear(out, 1.0)
        if len(out) < 3:
            return r
        e = np.roll(out[:, :2], -1, axis=0) - out[:, :2]
        ln = np.hypot(e[:, 0], e[:, 1])
        k = int(np.argmin(ln))
        if min_edge <= 0 or ln[k] >= min_edge or len(out) <= 4:
            return out
        # a short edge: remove its end vertex and square again
        r = np.delete(out, (k + 1) % len(out), axis=0)
    return r


def clip_halfplane(ring, a: float, b: float, c: float) -> np.ndarray:
    """Part of a ring where ``a x + b y + c <= 0`` (Sutherland-Hodgman, in plan; heights are interpolated)."""
    r = np.asarray(ring, np.float64)
    if len(r) == 0:
        return r
    v = a * r[:, 0] + b * r[:, 1] + c
    out = []
    n = len(r)
    for i in range(n):
        p, q = r[i], r[(i + 1) % n]
        vp, vq = v[i], v[(i + 1) % n]
        if vp <= 0:
            out.append(p)
        if (vp < 0 < vq) or (vq < 0 < vp):
            t = vp / (vp - vq)
            out.append(p + t * (q - p))
    out = np.asarray(out).reshape(-1, r.shape[1])
    if len(out) < 3 or abs(signed_area(out)) < 1e-9:
        return np.zeros((0, r.shape[1]))
    keep = [0]
    for i in range(1, len(out)):  # drop repeated points
        if np.hypot(*(out[i, :2] - out[keep[-1], :2])) > 1e-9:
            keep.append(i)
    if len(keep) > 1 and np.hypot(*(out[keep[-1], :2] - out[0, :2])) <= 1e-9:
        keep.pop()
    out = out[keep]
    return out if len(out) >= 3 else np.zeros((0, r.shape[1]))


def intersect_lines(p, d, q, e):
    """Crossing of the lines p + t d and q + s e (in plan), or None when parallel."""
    den = d[0] * e[1] - d[1] * e[0]
    if abs(den) < 1e-9:
        return None
    t = ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / den
    return np.asarray(p, np.float64) + t * np.asarray(d, np.float64)


def ring_from_lines(points, directions) -> np.ndarray | None:
    """Corners where each line meets the next (closed ring); None when two neighbours are parallel."""
    n = len(points)
    out = []
    for k in range(n):
        x = intersect_lines(points[k - 1], directions[k - 1], points[k], directions[k])
        if x is None:
            return None
        out.append(x)
    return np.asarray(out)


def newell(ring) -> np.ndarray:
    """Area-weighted normal of a 3D ring (its length is twice the area)."""
    p = np.asarray(ring, np.float64)[:, :3]
    q = np.roll(p, -1, axis=0)
    return np.array([((p[:, 1] - q[:, 1]) * (p[:, 2] + q[:, 2])).sum(),
                     ((p[:, 2] - q[:, 2]) * (p[:, 0] + q[:, 0])).sum(),
                     ((p[:, 0] - q[:, 0]) * (p[:, 1] + q[:, 1])).sum()])


def triangulate(ring) -> np.ndarray:
    """Triangles ``(k, 3)`` of a simple polygon, turning the same way as the ring.

    A 3D ring is triangulated in the plane it faces most.
    """
    from topolux.raster.volume import triangulate as ear_clip

    r = np.asarray(ring, np.float64)
    if len(r) < 3:
        return np.zeros((0, 3), np.int64)
    if r.shape[1] < 3:
        tris = ear_clip(r[:, :2])
        return tris[:, ::-1] if signed_area(r) < 0 else tris
    nrm = newell(r)
    ax = int(np.argmax(np.abs(nrm)))
    tris = ear_clip(r[:, [k for k in range(3) if k != ax]])
    p = r[:, :3]
    tn = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
    flip = tn @ nrm < 0
    tris[flip] = tris[flip][:, ::-1]
    return tris


def polygon_iou(a, b, res: float) -> float:
    """Overlap (intersection over union) of two rings, counted on a grid of cell ``res``."""
    from topolux import accel

    ra, rb = np.asarray(a, np.float64)[:, :2], np.asarray(b, np.float64)[:, :2]
    both = np.vstack([ra, rb])
    x0, y0 = both.min(axis=0) - res
    x1, y1 = both.max(axis=0) + res
    nc, nr = int(math.ceil((x1 - x0) / res)), int(math.ceil((y1 - y0) / res))
    ma = accel.polygon_mask(ra, [0, len(ra)], x0, y1, res, nr, nc).astype(bool)
    mb = accel.polygon_mask(rb, [0, len(rb)], x0, y1, res, nr, nc).astype(bool)
    u = (ma | mb).sum()
    return float((ma & mb).sum() / u) if u else 0.0

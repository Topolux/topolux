"""Measurements on height models: coordinates, distances, areas, profiles and cross-sections.

Everything works in the project's absolute coordinates (easting, northing,
height). Surfaces are :class:`topolux.raster.volume.HeightSurface` objects,
usually the DSM and DTM; heights are interpolated between cell centres and
only the cells a measurement needs are read, so a memory-mapped model of
any size is fine.
"""

from __future__ import annotations

import math

import numpy as np

from topolux import accel
from topolux.raster.volume import HeightSurface
from topolux.vector.model import close_ring, ring_area


def as_points(coords, min_points: int = 1) -> np.ndarray:
    """``(N, 2)`` or ``(N, 3)`` float array of vertices; a third column of NaN means "no height"."""
    a = np.atleast_2d(np.asarray(coords, np.float64))
    if a.ndim != 2 or a.shape[1] not in (2, 3):
        raise ValueError("coordinates must be (x, y) or (x, y, z) per vertex")
    if len(a) < min_points:
        raise ValueError(f"needs at least {min_points} vertices")
    if not np.isfinite(a[:, :2]).all():
        raise ValueError("a vertex has no x or y")
    if a.shape[1] == 3 and not np.isfinite(a[:, 2]).any():
        a = a[:, :2]
    return a


def has_z(pts: np.ndarray) -> bool:
    return pts.shape[1] == 3 and bool(np.isfinite(pts[:, 2]).all())


def heights(surface: HeightSurface, x, y) -> np.ndarray:
    """Absolute heights at points (x, y): bilinear between cell centres, NaN outside the model.

    Cells without data are left out of the interpolation (the weights of the
    others are renormalised), so a point next to a small hole still gets a
    height; a point whose four cells are all empty gets NaN.
    """
    x = np.atleast_1d(np.asarray(x, np.float64))
    y = np.atleast_1d(np.asarray(y, np.float64))
    s = surface.spec
    fc = (x - s.x_left) / s.res - 0.5
    fr = (s.y_top - y) / s.res - 0.5
    out = np.full(x.shape, np.nan)
    inside = (fc >= -0.5) & (fr >= -0.5) & (fc <= s.ncols - 0.5) & (fr <= s.nrows - 0.5)
    if not inside.any():
        return out
    fc, fr = fc[inside], fr[inside]
    c0 = np.clip(np.floor(fc).astype(np.int64), 0, max(s.ncols - 2, 0))
    r0 = np.clip(np.floor(fr).astype(np.int64), 0, max(s.nrows - 2, 0))
    c1 = np.minimum(c0 + 1, s.ncols - 1)
    r1 = np.minimum(r0 + 1, s.nrows - 1)
    ax = np.clip(fc - c0, 0.0, 1.0)
    ay = np.clip(fr - r0, 0.0, 1.0)
    g = surface.grid
    vals = np.stack([np.asarray(g[r0, c0], np.float64), np.asarray(g[r0, c1], np.float64),
                     np.asarray(g[r1, c0], np.float64), np.asarray(g[r1, c1], np.float64)])
    w = np.stack([(1 - ax) * (1 - ay), ax * (1 - ay), (1 - ax) * ay, ax * ay])
    ok = np.isfinite(vals)
    wsum = np.where(ok, w, 0.0).sum(axis=0)
    z = np.where(ok, vals * w, 0.0).sum(axis=0) / np.where(wsum > 1e-12, wsum, 1.0)
    z[wsum <= 1e-12] = np.nan
    out[inside] = z + surface.z_offset
    return out


def chainages(pts: np.ndarray) -> np.ndarray:
    """Horizontal distance from the first vertex to each vertex."""
    d = np.hypot(*np.diff(pts[:, :2], axis=0).T) if len(pts) > 1 else np.zeros(0)
    return np.concatenate([[0.0], np.cumsum(d)])


def sample_line(pts: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points along a polyline at most ``step`` apart, every vertex included.

    Returns ``(chainage, x, y)``.
    """
    if step <= 0:
        raise ValueError("step must be positive")
    xy = pts[:, :2]
    ch = chainages(pts)
    out_c, out_xy = [], []
    for i in range(len(xy) - 1):
        seg = ch[i + 1] - ch[i]
        if seg <= 0:
            continue
        n = max(1, int(math.ceil(seg / step - 1e-9)))
        t = np.arange(n) / n
        out_c.append(ch[i] + t * seg)
        out_xy.append(xy[i] + t[:, None] * (xy[i + 1] - xy[i]))
    out_c.append(ch[-1:])
    out_xy.append(xy[-1:])
    c = np.concatenate(out_c)
    p = np.concatenate(out_xy)
    return c, p[:, 0], p[:, 1]


def point_along(pts: np.ndarray, station: float) -> tuple[np.ndarray, np.ndarray]:
    """Position and unit direction of the polyline at a chainage."""
    ch = chainages(pts)
    station = float(np.clip(station, 0.0, ch[-1]))
    k = int(np.searchsorted(ch, station, side="right") - 1)
    k = min(max(k, 0), len(pts) - 2)
    while k < len(pts) - 2 and ch[k + 1] - ch[k] <= 0:
        k += 1
    a, b = pts[k, :2], pts[k + 1, :2]
    seg = max(ch[k + 1] - ch[k], 1e-12)
    d = (b - a) / seg
    return a + d * (station - ch[k]), d


def _step(surfaces: dict[str, HeightSurface], step: float | None) -> float:
    if step is not None:
        return float(step)
    if not surfaces:
        raise ValueError("a step is needed when no surface is given")
    return min(s.spec.res for s in surfaces.values())


def _finite(v) -> float | None:
    v = float(v)
    return v if math.isfinite(v) else None


# --- point, distance, area -------------------------------------------------------


def point(coords, surfaces: dict[str, HeightSurface] | None = None) -> dict:
    """Coordinates of one point and the height of each surface under it."""
    p = as_points(coords)[0]
    out = {"x": float(p[0]), "y": float(p[1]), "z": _finite(p[2]) if len(p) == 3 else None}
    for name, s in (surfaces or {}).items():
        out[f"z_{name.lower()}"] = _finite(heights(s, p[:1], p[1:2])[0])
    return out


def distance(coords, surface: HeightSurface | None = None, step: float | None = None) -> dict:
    """Length of a polyline: horizontal, straight in 3D, and along the surface.

    Vertex heights come from the coordinates (points picked in the 3D view)
    or else from ``surface``. ``length_3d_m`` joins the vertices with straight
    lines; ``surface_length_m`` follows the surface between them, sampled at
    ``step`` (default: the surface's cell size). Stretches without data count
    with their horizontal length and are reported as ``void_length_m``.
    """
    pts = as_points(coords, 2)
    ch = chainages(pts)
    out = {"length_2d_m": float(ch[-1]), "segments": len(pts) - 1}
    z = pts[:, 2] if has_z(pts) else (heights(surface, pts[:, 0], pts[:, 1]) if surface is not None else None)
    if z is not None and np.isfinite(z).all():
        d3 = np.sqrt(np.diff(ch) ** 2 + np.diff(z) ** 2)
        dz = float(z[-1] - z[0])
        out.update(length_3d_m=float(d3.sum()), z_start=float(z[0]), z_end=float(z[-1]), dz_m=dz,
                   slope_pct=100.0 * dz / ch[-1] if ch[-1] > 0 else None)
    if surface is not None:
        c, x, y = sample_line(pts, _step({"s": surface}, step))
        zs = heights(surface, x, y)
        dc = np.diff(c)
        both = np.isfinite(zs[1:]) & np.isfinite(zs[:-1])
        dz = np.where(both, np.diff(np.where(np.isfinite(zs), zs, 0.0)), 0.0)
        out["surface_length_m"] = float(np.sqrt(dc**2 + dz**2).sum())
        out["void_length_m"] = float(dc[~both].sum())
    return out


def _area_3d(ring: np.ndarray) -> float:
    """Area of a ring of 3D vertices (Newell's method), about its centroid for precision."""
    p = ring - ring.mean(axis=0)
    q = np.roll(p, -1, axis=0)
    return 0.5 * float(np.linalg.norm(np.cross(p, q).sum(axis=0)))


def area(coords, surface: HeightSurface | None = None) -> dict:
    """Planar and surface area of a polygon ring.

    ``area_2d_m2`` is the horizontal area. With vertex heights,
    ``area_3d_m2`` is the area of the polygon through them. ``surface_area_m2``
    drapes the polygon over ``surface``: the horizontal area times the mean
    slope factor ``sqrt(1 + gx^2 + gy^2)`` of the cells inside, exact on
    planes. Heights inside (min, max, mean) come with it.
    """
    ring = close_ring(as_points(coords, 3))
    if len(ring) < 3:
        raise ValueError("an area needs at least 3 vertices")
    xy = ring[:, :2]
    out = {"area_2d_m2": abs(ring_area(xy)),
           "perimeter_m": float(np.hypot(*np.diff(np.vstack([xy, xy[:1]]), axis=0).T).sum())}
    if has_z(ring):
        out["area_3d_m2"] = _area_3d(ring)
    if surface is None:
        return out
    x0, y0 = xy.min(axis=0)
    x1, y1 = xy.max(axis=0)
    sub, spec = surface.window(x0, y0, x1, y1, margin=2)
    offsets = np.array([0, len(xy)], np.int64)
    mask = accel.polygon_mask(np.ascontiguousarray(xy), offsets, spec.x_left, spec.y_top, spec.res,
                              spec.nrows, spec.ncols).astype(bool)
    if not mask.any():  # smaller than a cell: the height at the centre
        z = heights(surface, [xy[:, 0].mean()], [xy[:, 1].mean()])[0]
        out.update(surface_area_m2=out["area_2d_m2"] if math.isfinite(z) else None,
                   z_min=_finite(z), z_max=_finite(z), z_mean=_finite(z), void_area_m2=0.0)
        return out
    gy, gx = np.gradient(sub, spec.res) if min(sub.shape) > 1 else (np.zeros_like(sub), np.zeros_like(sub))
    factor = np.sqrt(1.0 + gx * gx + gy * gy)[mask]
    zin = sub[mask]
    good = np.isfinite(factor)
    cell = spec.res * spec.res
    out["surface_area_m2"] = out["area_2d_m2"] * float(factor[good].mean()) if good.any() else None
    fin = zin[np.isfinite(zin)]
    out.update(z_min=_finite(fin.min()) if fin.size else None, z_max=_finite(fin.max()) if fin.size else None,
               z_mean=_finite(fin.mean()) if fin.size else None,
               void_area_m2=float((~np.isfinite(zin)).sum() * cell))
    return out


# --- profiles and cross-sections ---------------------------------------------------


def _climb(z: np.ndarray) -> tuple[float, float]:
    d = np.diff(z)
    d = d[np.isfinite(d)]
    return float(d[d > 0].sum()), abs(float(d[d < 0].sum()))


def profile(coords, surfaces: dict[str, HeightSurface], step: float | None = None) -> dict:
    """Heights of each surface along a polyline.

    Returns chainage, x and y of the samples, ``z`` per surface (NaN without
    data), the chainage of each vertex and per surface the lowest and highest
    height and the total climb and descent.
    """
    pts = as_points(coords, 2)
    st = _step(surfaces, step)
    c, x, y = sample_line(pts, st)
    out = {"step_m": st, "length_m": float(c[-1]), "chainage": c, "x": x, "y": y, "z": {},
           "vertex_chainage": chainages(pts), "stats": {}}
    for name, s in surfaces.items():
        z = heights(s, x, y)
        out["z"][name] = z
        fin = z[np.isfinite(z)]
        up, down = _climb(z)
        out["stats"][name] = {"z_min": _finite(fin.min()) if fin.size else None,
                              "z_max": _finite(fin.max()) if fin.size else None,
                              "climb_m": up, "descent_m": down}
    return out


def chainage_text(s: float) -> str:
    """Station in the road-design style: ``1+234.50`` for 1234.5 m."""
    km = int(s // 1000)
    return f"{km}+{s - 1000 * km:06.2f}"


def cross_sections(axis, surfaces: dict[str, HeightSurface], interval: float, width: float,
                   step: float | None = None, start: float = 0.0) -> dict:
    """Sections perpendicular to an axis polyline every ``interval`` metres.

    Each section is ``width`` wide, centred on the axis; offsets are negative
    to the left and positive to the right looking along the axis. Stations
    run from ``start`` to the end of the axis, the end included. With two
    surfaces (e.g. DSM and DTM) each section also gets the area between them
    (``area_between_m2``, where the first is above the second).
    """
    pts = as_points(axis, 2)
    if interval <= 0 or width <= 0:
        raise ValueError("interval and width must be positive")
    st = _step(surfaces, step)
    length = float(chainages(pts)[-1])
    if length <= 0:
        raise ValueError("the axis has no length")
    stations = list(np.arange(max(0.0, start), length + 1e-9, interval))
    if not stations or length - stations[-1] > 1e-6:
        stations.append(length)
    n = max(1, int(math.ceil(0.5 * width / st - 1e-9)))
    offs = np.linspace(-0.5 * width, 0.5 * width, 2 * n + 1)
    names = list(surfaces)
    sections = []
    for s in stations:
        p, d = point_along(pts, s)
        right = np.array([d[1], -d[0]])
        x = p[0] + offs * right[0]
        y = p[1] + offs * right[1]
        sec = {"station_m": float(s), "label": chainage_text(float(s)), "x": float(p[0]), "y": float(p[1]),
               "bearing_deg": float(math.degrees(math.atan2(d[0], d[1])) % 360.0),
               "offset": offs, "xs": x, "ys": y, "z": {nm: heights(surfaces[nm], x, y) for nm in names}}
        if len(names) >= 2:
            diff = sec["z"][names[0]] - sec["z"][names[1]]
            diff = np.where(np.isfinite(diff), np.maximum(diff, 0.0), 0.0)
            sec["area_between_m2"] = float(((diff[1:] + diff[:-1]) * 0.5 * np.diff(offs)).sum())
        sections.append(sec)
    out = {"interval_m": float(interval), "width_m": float(width), "step_m": st, "length_m": length,
           "axis": pts, "surfaces": names, "sections": sections}
    if len(names) >= 2 and len(sections) > 1:  # average end areas
        a = np.array([q["area_between_m2"] for q in sections])
        sta = np.array([q["station_m"] for q in sections])
        out["volume_between_m3"] = float(((a[1:] + a[:-1]) * 0.5 * np.diff(sta)).sum())
    return out

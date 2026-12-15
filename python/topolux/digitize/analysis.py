"""Snapping, heights from a surface, statistics of a raster inside polygons and application maps.

All coordinates are absolute project coordinates (easting, northing,
height), the same as the project's GeoTIFFs.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from topolux import accel
from topolux.vector.model import Feature, polygon_area, polygon_rings

STATS = ("count", "mean", "std", "min", "max", "median")
ZONE_METHODS = ("quantile", "equal")


# -- snapping ------------------------------------------------------------------------------
def snap(x: float, y: float, tolerance: float, targets) -> tuple[float, float, str] | None:
    """The nearest vertex or edge point of ``targets`` within ``tolerance`` of (x, y).

    ``targets`` is a list of ``(vertices, closed)``: vertices ``(N, 2+)`` of
    a point, line or polygon ring. A vertex is preferred over a point on an
    edge when both are in reach. Returns ``(x, y, "vertex" | "edge")`` or None.
    """
    best_v, best_e = None, None
    p = np.array([x, y], np.float64)
    for verts, closed in targets:
        v = np.asarray(verts, np.float64)
        if v.ndim != 2 or not len(v):
            continue
        v = v[:, :2]
        d = np.hypot(*(v - p).T)
        i = int(np.argmin(d))
        if d[i] <= tolerance and (best_v is None or d[i] < best_v[0]):
            best_v = (float(d[i]), float(v[i, 0]), float(v[i, 1]))
        if len(v) < 2:
            continue
        a = v if closed else v[:-1]
        b = np.roll(v, -1, axis=0) if closed else v[1:]
        ab = b - a
        ll = (ab ** 2).sum(axis=1)
        t = np.clip(((p - a) * ab).sum(axis=1) / np.where(ll > 0, ll, 1.0), 0.0, 1.0)
        q = a + t[:, None] * ab
        dq = np.hypot(*(q - p).T)
        j = int(np.argmin(dq))
        if dq[j] <= tolerance and (best_e is None or dq[j] < best_e[0]):
            best_e = (float(dq[j]), float(q[j, 0]), float(q[j, 1]))
    if best_v is not None:
        return best_v[1], best_v[2], "vertex"
    if best_e is not None:
        return best_e[1], best_e[2], "edge"
    return None


# -- heights -------------------------------------------------------------------------------
def drape(parts, surface, step: float | None = None) -> list[np.ndarray]:
    """Vertices with heights from a height surface (DSM or DTM); NaN where the surface has none.

    With ``step`` (metres) lines and rings get extra vertices at that spacing
    first, so a 3D line follows the ground between the drawn vertices.
    """
    from topolux.measure.geometry import heights

    out = []
    for p in parts:
        a = np.atleast_2d(np.asarray(p, np.float64))[:, :2]
        if step and step > 0 and len(a) > 1:
            pts = [a[:1]]
            for s, e in zip(a[:-1], a[1:]):
                n = max(1, int(math.ceil(np.hypot(*(e - s)) / step)))
                t = np.arange(1, n + 1)[:, None] / n
                pts.append(s + t * (e - s))
            a = np.concatenate(pts)
        z = heights(surface, a[:, 0], a[:, 1])
        out.append(np.column_stack([a, z]))
    return out


# -- raster statistics ---------------------------------------------------------------------
def _window(reader, bounds):
    g = reader.geo
    xmin, ymin, xmax, ymax = bounds
    c0 = max(0, int(math.floor((xmin - g.x_left) / g.res)))
    r0 = max(0, int(math.floor((g.y_top - ymax) / g.res)))
    c1 = min(reader.cols, int(math.ceil((xmax - g.x_left) / g.res)))
    r1 = min(reader.rows, int(math.ceil((g.y_top - ymin) / g.res)))
    return r0, c0, r1, c1


def _values(reader, f: Feature, band: int):
    """Valid raster values inside a polygon, their cell centres (x, y) and the cell size."""
    g = reader.geo
    r0, c0, r1, c1 = _window(reader, f.bounds())
    if r1 <= r0 or c1 <= c0:
        return np.zeros(0), np.zeros((0, 2))
    data = reader.read(r0, c0, r1 - r0, c1 - c0)[..., band].astype(np.float64)
    xy, off = polygon_rings([f])
    x_left, y_top = g.x_left + c0 * g.res, g.y_top - r0 * g.res
    mask = accel.polygon_mask(xy, off, x_left, y_top, g.res, r1 - r0, c1 - c0).astype(bool)
    mask &= np.isfinite(data)
    if g.nodata is not None:
        mask &= data != g.nodata
    rr, cc = np.nonzero(mask)
    centres = np.column_stack([x_left + (cc + 0.5) * g.res, y_top - (rr + 0.5) * g.res])
    return data[rr, cc], centres


def zonal_stats(raster, polygons: list[Feature], band: int = 0) -> list[dict]:
    """Statistics of a raster's cells whose centres lie inside each polygon.

    ``raster`` is a GeoTIFF in the polygons' coordinates (an index map such as
    ``ndvi.tif``, a height model, a band of the reflectance map with
    ``band``). Cells without data are left out. Per polygon: ``count``,
    ``mean``, ``std`` (population), ``min``, ``max``, ``median`` (None when
    no cell has data), ``area_m2`` (the polygon) and ``covered_m2`` (the
    cells with data).
    """
    from topolux.raster.geotiff import GeoTiffReader

    reader = GeoTiffReader(raster)
    if not 0 <= band < reader.bands:
        raise ValueError(f"{Path(raster).name} has {reader.bands} band(s); there is no band {band + 1}")
    out = []
    for f in polygons:
        if f.kind != "Polygon":
            raise ValueError("statistics need polygons")
        v, _ = _values(reader, f, band)
        r = {"count": int(v.size), "area_m2": polygon_area(f), "covered_m2": float(v.size * reader.geo.res ** 2)}
        if v.size:
            r.update(mean=float(v.mean()), std=float(v.std()), min=float(v.min()), max=float(v.max()),
                     median=float(np.median(v)))
        else:
            r.update({k: None for k in STATS[1:]})
        out.append(r)
    return out


# -- application (prescription) maps -------------------------------------------------------
def zone_breaks(values: np.ndarray, zones: int, method: str = "quantile") -> np.ndarray:
    """The ``zones - 1`` class limits of the values: equal counts (quantile) or equal widths (equal)."""
    if zones < 1:
        raise ValueError("at least one zone is needed")
    if method not in ZONE_METHODS:
        raise ValueError(f"unknown zoning {method!r} (use {', '.join(ZONE_METHODS)})")
    v = np.asarray(values, np.float64)
    if zones == 1 or not v.size:
        return np.zeros(0)
    k = np.arange(1, zones) / zones
    if method == "quantile":
        return np.quantile(v, k)
    return v.min() + k * (v.max() - v.min())


def prescription(raster, fields: list[Feature], cell: float = 10.0, zones: int = 3, method: str = "quantile",
                 rates=None, band: int = 0, min_cover: float = 0.5) -> tuple[list[Feature], np.ndarray]:
    """A grid application map over field polygons from an index raster.

    Each field is covered with ``cell`` x ``cell`` metre squares (aligned to
    the field's lower-left corner); a square is kept when its centre lies in
    the field and raster cells with data cover at least ``min_cover`` of it.
    Its ``index_mean`` is the mean of those raster cells. Squares are put into
    ``zones`` classes over all fields together (1 = lowest index), and
    ``rates`` (one per zone, lowest index zone first) give each its
    application rate. Returns the squares as polygon features (props
    ``field``, ``zone``, ``index_mean``, ``rate``, ``area_m2``) and the
    class limits.
    """
    from topolux.raster.geotiff import GeoTiffReader

    if cell <= 0:
        raise ValueError("the cell size must be positive")
    if rates is not None:
        rates = [float(r) for r in rates]
        if len(rates) != zones:
            raise ValueError(f"give one rate per zone ({zones}), got {len(rates)}")
    reader = GeoTiffReader(raster)
    if not 0 <= band < reader.bands:
        raise ValueError(f"{Path(raster).name} has {reader.bands} band(s); there is no band {band + 1}")
    px_area = reader.geo.res ** 2
    squares = []  # (field index, x0, y0, mean)
    for fi, f in enumerate(fields):
        if f.kind != "Polygon":
            raise ValueError("an application map needs field polygons")
        v, xy = _values(reader, f, band)
        if not v.size:
            continue
        xmin, ymin, _, _ = f.bounds()
        ix = np.floor((xy[:, 0] - xmin) / cell).astype(np.int64)
        iy = np.floor((xy[:, 1] - ymin) / cell).astype(np.int64)
        key = ix * (int(iy.max()) + 1) + iy
        uniq, inv = np.unique(key, return_inverse=True)
        cnt = np.bincount(inv)
        mean = np.bincount(inv, weights=v) / cnt
        gx, gy = uniq // (int(iy.max()) + 1), uniq % (int(iy.max()) + 1)
        x0, y0 = xmin + gx * cell, ymin + gy * cell
        centre = np.column_stack([x0 + 0.5 * cell, y0 + 0.5 * cell])
        rxy, off = polygon_rings([f])
        inside = accel.points_in_polygon(centre, rxy, off).astype(bool)
        keep = inside & (cnt * px_area >= min_cover * cell * cell)
        for k in np.nonzero(keep)[0]:
            squares.append((fi, float(x0[k]), float(y0[k]), float(mean[k])))
    if not squares:
        raise ValueError("no part of the fields is covered by the raster")
    means = np.array([s[3] for s in squares])
    breaks = zone_breaks(means, zones, method)
    zone = 1 + np.searchsorted(breaks, means, side="right")
    out = []
    for (fi, x0, y0, m), z in zip(squares, zone):
        ring = np.array([[x0, y0], [x0 + cell, y0], [x0 + cell, y0 + cell], [x0, y0 + cell]])
        fname = fields[fi].props.get("name") or fields[fi].props.get("Name") or f"field {fi + 1}"
        props = {"field": str(fname), "zone": int(z), "index_mean": round(m, 6),
                 "rate": rates[int(z) - 1] if rates is not None else None, "area_m2": cell * cell}
        out.append(Feature("Polygon", [ring], props))
    return out, breaks


def zone_color(zone: int, zones: int) -> str:
    """Colour of a zone, red (lowest index) through yellow to green (highest)."""
    t = 0.0 if zones <= 1 else (zone - 1) / (zones - 1)
    r, g = (215, int(48 + t * 2 * (217 - 48))) if t <= 0.5 else (int(215 - (t - 0.5) * 2 * (215 - 26)), 217)
    b = int(39 + (1 - abs(2 * t - 1)) * (100 - 39)) if t <= 0.5 else int(100 - (t - 0.5) * 2 * (100 - 80))
    return f"#{r:02x}{g:02x}{b:02x}"

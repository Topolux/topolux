"""Building footprint candidates from the height models and the classified cloud.

Cells at least ``min_height`` above the DTM are building or vegetation.
Vegetation is taken out with the classified cloud (more vegetation than
building points in a cell) or, without one, by the roughness of the DSM
(roofs are planes, crowns are not). The remaining areas are cleaned with a
morphological opening, split into connected parts, traced at the cell
boundaries, simplified and squared; each squared edge is then moved onto the
median of the traced points it stands for, so the corners stay where the
data put them.

The outline found here is the roof outline as seen from above, eaves
included; :mod:`topolux.extract.building` moves it onto the walls when the
oblique photos show the facades.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from topolux import accel
from topolux.extract import geometry as geo
from topolux.raster.grid import GridSpec, resample_bilinear, sample_bilinear

BUILDING = 6
VEGETATION = (3, 4, 5)


@dataclass
class Footprint:
    """A footprint candidate: ``ring`` (n, 3) counter-clockwise, heights on the DTM."""

    ring: np.ndarray
    outline: np.ndarray  # traced boundary points (m, 2) the edges were fitted to
    score: float
    iou: float
    agreement: float
    area: float
    ground: float  # median DTM height inside
    top: float  # median DSM height inside (roof)
    notes: list[str] = field(default_factory=list)


def _class_counts(spec: GridSpec, points, classes):
    """Building and vegetation points per cell of ``spec``."""
    n = spec.nrows * spec.ncols
    if points is None or classes is None or len(points) == 0:
        return None, None
    p = np.asarray(points, np.float64)
    c = np.asarray(classes).reshape(-1)
    col = np.floor((p[:, 0] - spec.x_left) / spec.res).astype(np.int64)
    row = np.floor((spec.y_top - p[:, 1]) / spec.res).astype(np.int64)
    ok = (col >= 0) & (col < spec.ncols) & (row >= 0) & (row < spec.nrows)
    idx = row[ok] * spec.ncols + col[ok]
    cc = c[ok]
    bld = np.bincount(idx[cc == BUILDING], minlength=n).reshape(spec.nrows, spec.ncols)
    veg = np.bincount(idx[np.isin(cc, VEGETATION)], minlength=n).reshape(spec.nrows, spec.ncols)
    return bld, veg


def _rough(z: np.ndarray, res: float) -> np.ndarray:
    """Cells where the DSM bends sharply (second difference above a threshold)."""
    p = np.pad(z, 1, mode="edge")
    lap = np.abs(4 * z - p[:-2, 1:-1] - p[2:, 1:-1] - p[1:-1, :-2] - p[1:-1, 2:])
    with np.errstate(invalid="ignore"):
        return lap > max(0.3, 3.0 * res)


def _morph(mask: np.ndarray, radius: int, take_max_first: bool) -> np.ndarray:
    m = mask.astype(np.float32)
    if radius <= 0:
        return mask.copy()
    m = accel.minmax_filter(m, radius, take_max_first)
    m = accel.minmax_filter(m, radius, not take_max_first)
    return m > 0.5


def _trace(comp: np.ndarray, spec: GridSpec, r0: int, c0: int) -> np.ndarray | None:
    """Outer boundary of one component (cell edges), in project coordinates."""
    g = np.zeros((comp.shape[0] + 2, comp.shape[1] + 2), np.float32)
    g[1:-1, 1:-1] = comp
    _, closed, offs, xy = accel.contour_lines(g, [0.5])
    offs = np.asarray(offs).reshape(-1)
    xy = np.asarray(xy).reshape(-1, 2)
    best, best_area = None, 0.0
    for i in range(len(offs) - 1):
        if not closed[i]:
            continue
        line = xy[offs[i]:offs[i + 1]]
        if len(line) > 1 and np.allclose(line[0], line[-1], rtol=0, atol=1e-9):
            line = line[:-1]
        a = abs(geo.signed_area(line))
        if a > best_area:
            best, best_area = line, a
    if best is None or len(best) < 4:
        return None
    x = spec.x_left + (c0 - 1 + best[:, 0] + 0.5) * spec.res
    y = spec.y_top - (r0 - 1 + best[:, 1] + 0.5) * spec.res
    return np.c_[x, y]


def fit_edges(ring: np.ndarray, pts: np.ndarray, min_points: int = 3) -> np.ndarray:
    """Each edge of ``ring`` (counter-clockwise, 2D) moved along its normal onto the median of
    the points nearest to it; directions are kept, corners recomputed."""
    r = geo.ccw(np.asarray(ring, np.float64)[:, :2])
    n = len(r)
    a = r
    b = np.roll(r, -1, axis=0)
    d = b - a
    ln = np.hypot(d[:, 0], d[:, 1])
    if np.any(ln == 0):
        return r
    u = d / ln[:, None]
    nrm = np.c_[u[:, 1], -u[:, 0]]  # outward for a counter-clockwise ring
    # distance of every point to every segment
    rel = pts[:, None, :] - a[None]
    t = np.clip((rel * u[None]).sum(axis=2), 0, ln[None])
    foot = a[None] + t[..., None] * u[None]
    dist = np.hypot(*(pts[:, None, :] - foot).transpose(2, 0, 1))
    near = np.argmin(dist, axis=1)
    base = a.copy()
    for k in range(n):
        sel = near == k
        if sel.sum() >= min_points:
            off = float(np.median((rel[sel, k] * nrm[k]).sum(axis=1)))
            base[k] = a[k] + off * nrm[k]
    out = geo.ring_from_lines(base, u)
    if out is None:
        return r
    area0, area1 = geo.signed_area(r), geo.signed_area(out)
    if area1 <= 0 or abs(area1 - area0) > 0.3 * area0:
        return r
    return out


def find_footprints(dsm, dtm, bounds=None, *, points=None, classes=None, min_height: float = 2.5,
                    min_area: float = 20.0, res: float | None = None, square_tolerance: float = 20.0,
                    min_edge: float = 1.0) -> list[Footprint]:
    """Footprint candidates in ``bounds`` ``(xmin, ymin, xmax, ymax)`` (default: the whole DSM).

    ``dsm`` and ``dtm`` are :class:`topolux.raster.volume.HeightSurface`;
    ``points`` (n, 3) and ``classes`` (n,) the classified cloud in the same
    coordinates (optional). ``res`` is the working cell size (default: the
    DSM's). Returns the candidates, best score first.
    """
    s = dsm.spec
    if bounds is None:
        bounds = (s.x_left, s.y_top - s.nrows * s.res, s.x_left + s.ncols * s.res, s.y_top)
    z, spec = dsm.window(*bounds, margin=2)
    if res is not None and res > spec.res * 1.0001:
        dst = GridSpec.from_bounds(spec.x_left, spec.y_top - spec.nrows * spec.res,
                                   spec.x_left + spec.ncols * spec.res, spec.y_top, float(res))
        z = resample_bilinear(z, spec, dst)
        spec = dst
    ground = resample_bilinear(np.asarray(dtm.grid), dtm.spec, spec) + dtm.z_offset
    with np.errstate(invalid="ignore"):
        high = (z - ground) >= min_height
    bld, veg = _class_counts(spec, points, classes)
    if veg is not None:
        high &= ~(veg > bld)
    rough = _rough(z, spec.res)
    k = max(1, int(round(0.5 / spec.res)))
    mask = _morph(high, k, take_max_first=False)  # opening: thin bits and single trees go
    mask = _morph(mask, 1, take_max_first=True)  # closing: pin holes
    from topolux.classify.labels import label

    lab, nlab = label(mask)
    if nlab == 0:
        return []
    cell = spec.res * spec.res
    sizes = np.bincount(lab.ravel(), minlength=nlab + 1)
    rows, cols = np.nonzero(lab)
    order = np.argsort(lab[rows, cols], kind="stable")
    rows, cols = rows[order], cols[order]
    starts = np.concatenate([[0], np.cumsum(sizes[1:])])
    out = []
    for i in range(1, nlab + 1):
        if sizes[i] * cell < min_area:
            continue
        rr, cc = rows[starts[i - 1]:starts[i]], cols[starts[i - 1]:starts[i]]
        # the opening decides which cells form a building; the outline is traced on the cells
        # above the height threshold next to them, so the opening does not cut the corners
        r0, r1 = max(0, rr.min() - k), min(spec.nrows, rr.max() + 1 + k)
        c0, c1 = max(0, cc.min() - k), min(spec.ncols, cc.max() + 1 + k)
        core = (lab[r0:r1, c0:c1] == i).astype(np.float32)
        comp = high[r0:r1, c0:c1] & (accel.minmax_filter(core, k, True) > 0.5)
        if comp.shape[0] < 2 or comp.shape[1] < 2:
            continue
        outline = _trace(comp, spec, r0, c0)
        if outline is None:
            continue
        if bld is not None and (bld[rr, cc].sum() + veg[rr, cc].sum()) >= 20:
            nb, nv = bld[rr, cc].sum(), veg[rr, cc].sum()
            agreement = float(nb / (nb + nv))
            how = "classes"
        else:
            agreement = float(np.clip(1.0 - 2.0 * rough[rr, cc].mean(), 0.0, 1.0))
            how = "roughness"
        if agreement < 0.5:
            continue
        tol = max(0.2, 1.5 * spec.res)
        ring = geo.ccw(geo.simplify(geo.ccw(outline), tol))
        ring = geo.drop_collinear(ring, 3.0)
        if len(ring) < 3:
            continue
        sq = geo.regularize(ring, square_tolerance, min_edge)
        if len(sq) >= 3 and geo.signed_area(geo.ccw(sq)) > 0.5 * sizes[i] * cell:
            ring = geo.ccw(sq)
        ring = fit_edges(ring, outline)
        ring = geo.drop_collinear(ring, 1.0)
        area = abs(geo.signed_area(ring))
        if area < min_area or len(ring) < 3:
            continue
        sub = GridSpec(spec.x_left + c0 * spec.res, spec.y_top - r0 * spec.res, spec.res, r1 - r0, c1 - c0)
        m = accel.polygon_mask(ring, [0, len(ring)], sub.x_left, sub.y_top, sub.res, sub.nrows, sub.ncols)
        m = m.astype(bool)
        inter, union = (m & comp).sum(), (m | comp).sum()
        iou = float(inter / union) if union else 0.0
        zg = sample_bilinear(np.asarray(dtm.grid), dtm.spec, ring[:, 0], ring[:, 1]) + dtm.z_offset
        gmed = float(np.nanmedian(ground[rr, cc]))
        zg = np.where(np.isfinite(zg), zg, gmed)
        top = float(np.nanmedian(z[rr, cc]))
        notes = [f"vegetation test: {how}"]
        out.append(Footprint(np.c_[ring, zg], outline, round(iou * agreement, 3), round(iou, 3),
                             round(agreement, 3), float(area), gmed, top, notes))
    out.sort(key=lambda f: -f.score)
    return out


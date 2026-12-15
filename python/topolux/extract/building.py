"""Walls and roofs of one footprint candidate: the outline moved onto the walls, roof planes, LOD2.

The points around the footprint are split into planes (region growing in
the C++ core, :func:`topolux.accel.segment_planes`).

* **Walls.** Vertical planes (facade points, from the oblique photos) that
  run along an edge of the roof outline and cover enough of it move that
  edge onto the wall. The roof outline includes the eaves; the wall line is
  where the building stands on the ground, which is what the cadastre
  draws. Edges without facade points keep the roof outline and are marked.
* **Roof.** The other planes above the eaves are the roof faces. One plane
  is a flat or shed roof. Several planes are taken as a convex roof (gable,
  hip, pyramid): the roof is the lowest of the planes at each point, and it
  is kept only when the roof points fit it. Roofs that do not fit (valleys,
  dormers, L-shaped gables) fall back to a block (LOD1) at the median roof
  height, and the candidate says so.
* **LOD2 solid.** Ground face at the lowest DTM height of the footprint,
  one wall per footprint edge up to the roof, roof faces cut at the walls
  (no overhang), all faces turned outwards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from topolux import accel
from topolux.extract import geometry as geo


@dataclass
class Building:
    ring: np.ndarray  # footprint on the walls (n, 3), counter-clockwise, z = DTM
    edge_source: list[str]  # per edge: "wall" or "roof outline"
    overhang: list[float | None]  # per edge: how far the roof outline stood outside the wall (m)
    roof_type: str
    lod: str  # "2.2" or "1.2"
    faces: list[tuple[str, np.ndarray]]  # ("ground" | "wall" | "roof", ring (k, 3))
    ground: float
    eave: float
    ridge: float
    rms: float | None
    planes: int
    notes: list[str] = field(default_factory=list)


@dataclass
class Settings:
    radius: float = 0.5  # neighbourhood of a point for its normal (m)
    max_angle: float = 10.0  # degrees between a point's normal and its plane
    max_dist: float = 0.08  # metres from the plane
    min_points: int = 40
    wall_angle: float = 15.0  # degrees: wall plane against footprint edge
    max_shift: float = 1.5  # metres: farthest a wall may stand from the roof outline
    min_cover: float = 0.3  # share of an edge the wall points must cover
    max_points: int = 300_000


def _crop(xyz: np.ndarray, ring: np.ndarray, margin: float, zmin: float) -> np.ndarray:
    lo = ring[:, :2].min(axis=0) - margin
    hi = ring[:, :2].max(axis=0) + margin
    sel = ((xyz[:, 0] >= lo[0]) & (xyz[:, 0] <= hi[0]) & (xyz[:, 1] >= lo[1]) & (xyz[:, 1] <= hi[1])
           & (xyz[:, 2] >= zmin))
    return xyz[sel]


def _plane_z(pl, x, y):
    a, b, c, d = pl
    return -(a * x + b * y + d) / c


def _envelope(planes, x, y):
    return np.min(np.stack([_plane_z(p, x, y) for p in planes]), axis=0)


def _edge_top(planes, p0, p1):
    """Breakpoints (t, z) of the lowest roof plane along the segment p0-p1."""
    z0 = np.array([_plane_z(p, p0[0], p0[1]) for p in planes])
    z1 = np.array([_plane_z(p, p1[0], p1[1]) for p in planes])
    ts = [0.0, 1.0]
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            den = (z1[i] - z0[i]) - (z1[j] - z0[j])
            if abs(den) > 1e-12:
                t = (z0[j] - z0[i]) / den
                if 1e-9 < t < 1 - 1e-9:
                    ts.append(float(t))
    ts = np.unique(ts)
    z = np.min(z0[:, None] + ts[None] * (z1 - z0)[:, None], axis=0)
    keep = [0]
    for k in range(1, len(ts) - 1):  # drop points where the top line runs straight on
        s1 = (z[k] - z[keep[-1]]) / (ts[k] - ts[keep[-1]])
        s2 = (z[k + 1] - z[k]) / (ts[k + 1] - ts[k])
        if abs(s1 - s2) > 1e-9:
            keep.append(k)
    keep.append(len(ts) - 1)
    return ts[keep], z[keep]


def _walls(ring2, pts, labels, planes, s: Settings):
    """Edges moved onto vertical planes; returns (ring or None, sources, overhangs).

    The edges matched to a wall also take the direction of the walls: the
    main direction of the matched planes (right angles kept) turns the edges
    that were squared to the old one, then each matched edge goes through
    the median of its wall points.
    """
    n = len(ring2)
    a = ring2
    d = np.roll(ring2, -1, axis=0) - ring2
    ln = np.hypot(d[:, 0], d[:, 1])
    u = d / ln[:, None]
    nrm = np.c_[u[:, 1], -u[:, 0]]
    vert = [j for j, p in enumerate(planes) if abs(p[2]) < math.sin(math.radians(10.0))]
    groups = {j: pts[labels == j] for j in vert}
    match: list[int | None] = [None] * n
    for k in range(n):
        best_n = 0
        for j in vert:
            p = planes[j]
            w = np.array([-p[1], p[0]])
            w /= max(np.hypot(*w), 1e-12)
            ang = math.degrees(math.acos(min(1.0, abs(float(w @ u[k])))))
            if ang > s.wall_angle:
                continue
            q = groups[j]
            if np.ptp(q[:, 2]) < 1.0:  # a wall stands at least a metre high
                continue
            rel = q[:, :2] - a[k]
            if abs(float(np.median(rel @ nrm[k]))) > s.max_shift:
                continue
            t = rel @ u[k]
            cover = (min(t.max(), ln[k]) - max(t.min(), 0.0)) / ln[k]
            if cover >= s.min_cover and len(q) > best_n:
                match[k], best_n = j, len(q)
    if all(j is None for j in match):
        return None, ["roof outline"] * n, [None] * n
    # main direction of the matched walls (length-weighted mean of 4 x angle)
    sx = sy = 0.0
    for j in {j for j in match if j is not None}:
        p = planes[j]
        th = math.atan2(p[0], -p[1])
        sx += len(groups[j]) * math.cos(4 * th)
        sy += len(groups[j]) * math.sin(4 * th)
    theta = math.atan2(sy, sx) / 4.0
    new_u = u.copy()
    for k in range(n):
        ak = math.atan2(u[k, 1], u[k, 0])
        q = round((ak - theta) / (math.pi / 2))
        if abs(ak - theta - q * math.pi / 2) <= math.radians(s.wall_angle):
            t = theta + q * math.pi / 2
            new_u[k] = (math.cos(t), math.sin(t))
    new_n = np.c_[new_u[:, 1], -new_u[:, 0]]
    mid = a + 0.5 * d
    base = mid.copy()  # unmatched edges turn about their middle
    src = ["roof outline"] * n
    over: list[float | None] = [None] * n
    for k, j in enumerate(match):
        if j is None:
            continue
        off = float(np.median((groups[j][:, :2] - mid[k]) @ new_n[k]))
        base[k] = mid[k] + off * new_n[k]
        src[k] = "wall"
        over[k] = round(-float(np.median((groups[j][:, :2] - a[k]) @ nrm[k])), 3)
    out = geo.ring_from_lines(base, new_u)
    if out is None or geo.signed_area(out) <= 0 or geo.signed_area(out) < 0.5 * geo.signed_area(ring2):
        return None, ["roof outline"] * n, [None] * n
    return out, src, over


def _roof(planes, ring2, pts, labels, ground, top, s: Settings):
    """Roof planes that fit as a lowest-of envelope; returns (planes kept, type, rms)."""
    mid = ground + 0.5 * (top - ground)
    inside = accel.points_in_polygon(pts[:, :2], ring2, [0, len(ring2)]).astype(bool)
    cands = []
    for j, p in enumerate(planes):
        if p[2] < math.cos(math.radians(70.0)):
            continue
        sel = (labels == j) & inside
        if sel.sum() < s.min_points or np.median(pts[sel, 2]) < mid:
            continue
        cands.append((int(sel.sum()), j))
    if not cands:
        return [], "unknown", None
    cands.sort(reverse=True)
    total = sum(c for c, _ in cands)
    cands = [(c, j) for c, j in cands if c >= 0.05 * total]
    use = [j for _, j in cands]
    tol = max(2.5 * s.max_dist, 0.15)
    while use:
        pl = [planes[j] for j in use]
        sel = np.isin(labels, use) & inside
        q = pts[sel]
        res = q[:, 2] - _envelope(pl, q[:, 0], q[:, 1])
        rms = float(np.sqrt(np.mean(res ** 2)))
        if rms <= tol:
            if len(pl) == 1:
                slope = math.degrees(math.acos(min(1.0, abs(pl[0][2]))))
                kind = "flat" if slope < 5.0 else "shed"
            else:
                kind = "gable" if len(pl) == 2 else "hip"
            return pl, kind, rms
        use = use[:-1]  # leave out the smallest plane and try again
    return [], "complex", None


def _solid(ring2, planes, g, m):
    """Faces of the closed building: ground, walls, roof (local coordinates + m)."""
    faces = []
    n = len(ring2)
    faces.append(("ground", np.c_[ring2[::-1], np.full(n, g)]))
    for k in range(n):
        p0, p1 = ring2[k], ring2[(k + 1) % n]
        ts, zs = _edge_top(planes, p0, p1)
        top = [np.r_[p0 + t * (p1 - p0), z] for t, z in zip(ts[::-1], zs[::-1])]
        faces.append(("wall", np.array([np.r_[p0, g], np.r_[p1, g]] + top)))
    for i, pl in enumerate(planes):
        poly = ring2.copy()
        for j, other in enumerate(planes):
            if j == i:
                continue
            A = -pl[0] / pl[2] + other[0] / other[2]
            B = -pl[1] / pl[2] + other[1] / other[2]
            C = -pl[3] / pl[2] + other[3] / other[2]
            poly = geo.clip_halfplane(poly, A, B, C)
            if len(poly) == 0:
                break
        if len(poly) >= 3:
            poly = geo.drop_collinear(poly, 0.01)
            faces.append(("roof", np.c_[poly, _plane_z(pl, poly[:, 0], poly[:, 1])]))
    return [(kind, f + m) for kind, f in faces]


def model(footprint, xyz, dtm=None, settings: Settings | None = None, walls: bool = True) -> Building:
    """Walls, roof and LOD2 solid of a :class:`~topolux.extract.footprints.Footprint`.

    ``xyz`` is the dense cloud in project coordinates (oblique photos give
    the facade points); ``dtm`` a height surface for the footprint heights.
    """
    s = settings or Settings()
    ring = np.asarray(footprint.ring, np.float64)
    ground_med, top = float(footprint.ground), float(footprint.top)
    notes = []
    pts = _crop(np.asarray(xyz, np.float64), ring, s.max_shift + 1.0, ground_med + 0.3)
    if len(pts) > s.max_points:
        pts = pts[:: int(math.ceil(len(pts) / s.max_points))]
    m = pts.mean(axis=0) if len(pts) else np.r_[ring[:, :2].mean(axis=0), ground_med]
    loc = pts - m
    r2 = ring[:, :2] - m[:2]
    if len(loc) >= s.min_points:
        labels, planes, _, _ = accel.segment_planes(loc, s.radius, math.radians(s.max_angle), s.max_dist,
                                                    s.min_points)
    else:
        labels, planes = np.full(len(loc), -1), np.zeros((0, 4))
        notes.append("too few points around the building for walls and roof planes")
    n = len(r2)
    src, over = ["roof outline"] * n, [None] * n
    if walls and len(planes):
        moved, src, over = _walls(r2, loc, labels, planes, s)
        if moved is not None:
            r2 = moved
    if "wall" not in src:
        notes.append("no facade points: the footprint is the roof outline (eaves included)")
    elif "roof outline" in src:
        notes.append(f"{src.count('roof outline')} of {len(src)} edges have no facade points "
                     "and follow the roof outline")
    # heights on the footprint corners
    if dtm is not None:
        from topolux.raster.grid import sample_bilinear

        zg = sample_bilinear(np.asarray(dtm.grid), dtm.spec, r2[:, 0] + m[0], r2[:, 1] + m[1]) + dtm.z_offset
        zg = np.where(np.isfinite(zg), zg, ground_med)
    else:
        zg = np.full(len(r2), ground_med)
    g = float(np.min(zg))
    pl, kind, rms = _roof(planes, r2, loc, labels, ground_med - m[2], top - m[2], s) if len(planes) else \
        ([], "unknown", None)
    lod = "2.2"
    if not pl:
        lod = "1.2"
        pl = [np.array([0.0, 0.0, 1.0, -(top - m[2])])]
        notes.append("roof shape not recognised: block at the median roof height (LOD1)")
    faces = _solid(r2, pl, g - m[2], m)
    roofs = [f for k, f in faces if k == "roof"]
    zr = np.concatenate([f[:, 2] for f in roofs]) if roofs else np.array([top])
    eave = float(np.min(_envelope(pl, r2[:, 0], r2[:, 1])) + m[2])
    return Building(np.c_[r2 + m[:2], zg], src, over, kind if lod == "2.2" else "block", lod, faces, g, eave,
                    float(zr.max()), rms, len(pl) if lod == "2.2" else 0, notes)

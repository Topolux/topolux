"""Pure NumPy versions of the compiled kernels.

They give the same results as the C++ core and serve as fallback and as
the reference in tests. Grids are north-up: row 0 is the northern edge,
``y_top`` is the y coordinate of that edge and ``x_left`` the western edge.
"""

from __future__ import annotations

import numpy as np

REDUCERS = ("max", "min", "mean")


def rasterize(xyz: np.ndarray, x_left: float, y_top: float, res: float, nrows: int, ncols: int,
              reducer: str = "max"):
    """Grid point heights. Returns (grid float32 with NaN as nodata, count int32)."""
    if reducer not in REDUCERS:
        raise ValueError(f"reducer must be one of {REDUCERS}")
    xyz = np.asarray(xyz, dtype=np.float64)
    col = np.floor((xyz[:, 0] - x_left) / res).astype(np.int64)
    row = np.floor((y_top - xyz[:, 1]) / res).astype(np.int64)
    ok = (col >= 0) & (col < ncols) & (row >= 0) & (row < nrows) & np.isfinite(xyz[:, 2])
    flat = row[ok] * ncols + col[ok]
    z = xyz[ok, 2]
    n = nrows * ncols
    count = np.bincount(flat, minlength=n).astype(np.int32)
    grid = np.full(n, np.nan, dtype=np.float64)
    if len(flat):
        if reducer == "mean":
            s = np.bincount(flat, weights=z, minlength=n)
            has = count > 0
            grid[has] = s[has] / count[has]
        else:
            # sort by cell, then by height; take the last (max) or first (min) per cell
            order = np.lexsort((z, flat))
            fs, zs = flat[order], z[order]
            if reducer == "max":
                last = np.r_[fs[1:] != fs[:-1], True]
                grid[fs[last]] = zs[last]
            else:
                first = np.r_[True, fs[1:] != fs[:-1]]
                grid[fs[first]] = zs[first]
    return grid.reshape(nrows, ncols).astype(np.float32), count.reshape(nrows, ncols)


def fill_nodata(grid: np.ndarray, iterations: int) -> np.ndarray:
    """Fill NaN cells with the mean of valid 8-neighbours, one ring per pass."""
    g = np.array(grid, dtype=np.float32)
    for _ in range(iterations):
        nan = np.isnan(g)
        if not nan.any():
            break
        v = np.where(nan, 0.0, g)
        w = (~nan).astype(np.float32)
        pv = np.pad(v, 1)
        pw = np.pad(w, 1)
        s = np.zeros_like(v)
        c = np.zeros_like(w)
        for dr in (0, 1, 2):
            for dc in (0, 1, 2):
                if dr == 1 and dc == 1:
                    continue
                s += pv[dr : dr + g.shape[0], dc : dc + g.shape[1]]
                c += pw[dr : dr + g.shape[0], dc : dc + g.shape[1]]
        upd = nan & (c > 0)
        if not upd.any():
            break
        g[upd] = s[upd] / c[upd]
    return g


def minmax_filter(grid: np.ndarray, radius: int, take_max: bool) -> np.ndarray:
    """Separable square-window min/max; cells outside the grid are ignored."""
    g = np.array(grid, dtype=np.float32)
    if radius <= 0:
        return g
    fill = -np.inf if take_max else np.inf
    red = np.max if take_max else np.min
    for axis in (1, 0):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (radius, radius)
        p = np.pad(g, pad, constant_values=fill)
        win = np.lib.stride_tricks.sliding_window_view(p, 2 * radius + 1, axis=axis)
        g = red(win, axis=-1).astype(np.float32)
    return g


def _distort(x, y, b):
    """Distorted normalized coordinates; NaN past the lens model's turning point (``Brown::project``)."""
    from topolux.core.camera import monotonic_r2

    k1, k2, p1, p2, k3, k4, k5, k6 = b[4:12]
    x = np.where(x * x + y * y <= monotonic_r2(b), x, np.nan)
    y = np.where(np.isfinite(x), y, np.nan)
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    radial = (1 + k1 * r2 + k2 * r4 + k3 * r6) / (1 + k4 * r2 + k5 * r4 + k6 * r6)
    xy = x * y
    return x * radial + 2 * p1 * xy + p2 * (r2 + 2 * x * x), y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * xy


def _project_cells(P, brown, R, t, motion=None, readout=0.0, height=0):
    """Pixels (COLMAP convention), depth and the in-front mask of world points (rolling shutter aware).

    Mirrors ``project_world`` in cpp/common/rolling.hpp: the row time of a
    point is found by three fixed-point steps from the middle row.
    """
    x0 = np.asarray(P, float) @ np.asarray(R, float).T + np.asarray(t, float)
    on = motion is not None and readout > 0 and height > 0 and np.any(np.asarray(motion) != 0)
    m = np.asarray(motion, float).reshape(6) if on else None
    s = np.zeros(len(x0))
    front = np.ones(len(x0), bool)
    for it in range(4 if on else 1):
        if on:
            z = x0 - s[:, None] * m[3:]
            pc = z + np.cross(s[:, None] * m[:3], z)
        else:
            pc = x0
        z = pc[:, 2]
        front &= z > 0
        zs = np.where(z > 0, z, 1.0)
        xd, yd = _distort(pc[:, 0] / zs, pc[:, 1] / zs, brown)
        u = brown[0] * xd + brown[2]
        v = brown[1] * yd + brown[3]
        if on and it < 3:
            s = readout * (np.where(np.isfinite(v), v, 0.5 * height) / height - 0.5)
    return u, v, z, front


def ortho_update(dsm: np.ndarray, x_left: float, y_top: float, res: float, brown: np.ndarray,
                 R: np.ndarray, t: np.ndarray, image: np.ndarray, best: np.ndarray, out: np.ndarray,
                 edge_margin: float = 0.05, motion=None, readout: float = 0.0) -> int:
    """Colour DSM cells from one image where it sees them better than before.

    The score of a cell is its normalized distance from the image center
    (0 at the center, 1 at the corner). A cell takes this image's colour
    when the score is lower than ``best``. ``best`` and ``out`` are updated
    in place. Returns the number of updated cells.
    """
    nrows, ncols = dsm.shape
    h, w = image.shape[:2]
    rr, cc = np.mgrid[0:nrows, 0:ncols]
    X = x_left + (cc + 0.5) * res
    Y = y_top - (rr + 0.5) * res
    Z = dsm.astype(np.float64)
    valid = np.isfinite(Z)
    P = np.stack([X[valid], Y[valid], Z[valid]], axis=1)
    u, v, _, front = _project_cells(P, brown, R, t, motion, readout, h)
    u = np.where(front, u, 0) - 0.5  # to pixel-center indexing
    v = np.where(front, v, 0) - 0.5
    mu, mv = edge_margin * w, edge_margin * h
    inside = front & (u >= max(mu, 0)) & (u <= min(w - 1 - mu, w - 1))
    inside &= (v >= max(mv, 0)) & (v <= min(h - 1 - mv, h - 1))
    du = (u + 0.5 - w / 2) / (w / 2)
    dv = (v + 0.5 - h / 2) / (h / 2)
    score = np.sqrt((du * du + dv * dv) / 2.0)
    vr, vc = np.nonzero(valid)
    cur = best[vr, vc]
    take = inside & (score < cur)
    if not take.any():
        return 0
    u, v, score, vr, vc = u[take], v[take], score[take], vr[take], vc[take]
    u0 = np.clip(np.floor(u).astype(np.int64), 0, w - 2) if w > 1 else np.zeros(len(u), np.int64)
    v0 = np.clip(np.floor(v).astype(np.int64), 0, h - 2) if h > 1 else np.zeros(len(v), np.int64)
    fu = (u - u0)[:, None]
    fv = (v - v0)[:, None]
    img = image.reshape(h, w, -1).astype(np.float32)
    u1 = np.minimum(u0 + 1, w - 1)
    v1 = np.minimum(v0 + 1, h - 1)
    col = (
        img[v0, u0] * (1 - fu) * (1 - fv)
        + img[v0, u1] * fu * (1 - fv)
        + img[v1, u0] * (1 - fu) * fv
        + img[v1, u1] * fu * fv
    )
    best[vr, vc] = score
    out[vr, vc] = np.clip(np.rint(col), 0, 255).astype(out.dtype)
    return int(len(vr))


def ortho_accumulate(dsm, x_left, y_top, res, brown, R, t, image, best, wsum, acc, edge_margin=0.02,
                     blend=0.05, visibility=True, buffer_scale=1.0, occlusion_tol=1.0, motion=None,
                     readout=0.0) -> int:
    """True-orthophoto accumulation of one image (see the C++ kernel for the model).

    ``best``, ``wsum`` and ``acc`` change in place.
    """
    nrows, ncols = dsm.shape
    h, w = image.shape[:2]
    ch = image.shape[2]
    vr, vc = np.nonzero(np.isfinite(dsm))
    P = np.stack([x_left + (vc + 0.5) * res, y_top - (vr + 0.5) * res, dsm[vr, vc].astype(np.float64)], axis=1)
    u, v, z, front = _project_cells(P, brown, R, t, motion, readout, h)
    keep = front
    if visibility:
        bs = max(1.0, float(buffer_scale))
        bw, bh = int(np.ceil(w / bs)), int(np.ceil(h / bs))
        inimg = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        bu = np.minimum((np.where(inimg, u, 0) / bs).astype(np.int64), bw - 1)
        bv = np.minimum((np.where(inimg, v, 0) / bs).astype(np.int64), bh - 1)
        depth = np.full(bw * bh, np.inf, np.float32)
        np.minimum.at(depth, (bv * bw + bu)[inimg], z[inimg].astype(np.float32))
    mu, mv = max(edge_margin * w, 0.0), max(edge_margin * h, 0.0)
    keep &= (u >= mu) & (u <= w - mu) & (v >= mv) & (v <= h - mv)
    if visibility:
        keep &= z <= depth[bv * bw + bu] + occlusion_tol
    du = (u - w / 2) / (w / 2)
    dv = (v - h / 2) / (h / 2)
    score = np.sqrt((du * du + dv * dv) / 2.0).astype(np.float32)
    cur = best[vr, vc]
    if blend <= 0:
        keep &= score < cur
    else:
        keep &= score - cur <= 8.0 * blend
    if not keep.any():
        return 0
    r, c, uu, vv, s, cur = vr[keep], vc[keep], u[keep] - 0.5, v[keep] - 0.5, score[keep], cur[keep]
    u0 = np.clip(np.floor(uu).astype(np.int64), 0, max(w - 2, 0))
    v0 = np.clip(np.floor(vv).astype(np.int64), 0, max(h - 2, 0))
    u1, v1 = np.minimum(u0 + 1, w - 1), np.minimum(v0 + 1, h - 1)
    fu = np.clip(uu - u0, 0, 1)[:, None]
    fv = np.clip(vv - v0, 0, 1)[:, None]
    img = image.reshape(h, w, ch).astype(np.float32)
    col = (img[v0, u0] * (1 - fu) * (1 - fv) + img[v0, u1] * fu * (1 - fv) + img[v1, u0] * (1 - fu) * fv
           + img[v1, u1] * fu * fv)
    if image.dtype.kind == "f":  # NaN pixels are masked: leave those cells to other images
        good = np.isfinite(img[v0, u0]).all(1) & np.isfinite(img[v0, u1]).all(1) & \
            np.isfinite(img[v1, u0]).all(1) & np.isfinite(img[v1, u1]).all(1)
        if not good.all():
            r, c, s, cur, col = r[good], c[good], s[good], cur[good], col[good]
            if not len(r):
                return 0
    if blend <= 0:
        best[r, c] = s
        wsum[r, c] = 1.0
        acc[r, c] = col
        return int(len(r))
    nb = np.minimum(cur, s)
    with np.errstate(invalid="ignore", over="ignore"):
        f = np.where(np.isfinite(cur), np.exp(-(cur - nb) / blend), 0.0).astype(np.float32)
    wgt = np.exp(-(s - nb) / blend).astype(np.float32)
    best[r, c] = nb
    wsum[r, c] = wsum[r, c] * f + wgt
    acc[r, c] = acc[r, c] * f[:, None] + wgt[:, None] * col
    return int(len(r))


def _project_points(P, brown, R, t):
    pc = np.asarray(P, float) @ np.asarray(R).T + t
    z = pc[:, 2]
    zs = np.where(z > 0, z, 1.0)
    xd, yd = _distort(pc[:, 0] / zs, pc[:, 1] / zs, brown)
    u = brown[0] * xd + brown[2]
    v = brown[1] * yd + brown[3]
    bad = z <= 0
    u[bad] = np.nan
    v[bad] = np.nan
    return u, v, z


def face_views(V, F, brown, R, t, width, height, score, uv, buffer_scale=1.0, depth_tol=0.01, edge_margin=0.01) -> int:
    """Reference for the C++ ``face_views`` (see cpp/mesh/views.hpp); fills ``score`` and ``uv``."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    pu, pv, pz = _project_points(V, brown, R, t)
    bs = max(1.0, float(buffer_scale))
    bw, bh = int(np.ceil(width / bs)), int(np.ceil(height / bs))
    zbuf = np.full((bh, bw), np.inf, np.float32)
    a, b, c = F[:, 0], F[:, 1], F[:, 2]
    front = (pz[a] > 0) & (pz[b] > 0) & (pz[c] > 0) & np.isfinite(pu[a]) & np.isfinite(pu[b]) & np.isfinite(pu[c])
    for f in np.nonzero(front)[0]:
        ia, ib, ic = F[f]
        ax, ay, bx, by, cx, cy = pu[ia] / bs, pv[ia] / bs, pu[ib] / bs, pv[ib] / bs, pu[ic] / bs, pv[ic] / bs
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(area) < 1e-12:
            continue
        x0 = max(0, int(np.floor(min(ax, bx, cx))))
        x1 = min(bw - 1, int(np.ceil(max(ax, bx, cx))))
        y0 = max(0, int(np.floor(min(ay, by, cy))))
        y1 = min(bh - 1, int(np.ceil(max(ay, by, cy))))
        if x1 < x0 or y1 < y0:
            continue
        px, py = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        wa = ((cx - bx) * (py - by) - (cy - by) * (px - bx)) / area
        wb = ((ax - cx) * (py - cy) - (ay - cy) * (px - cx)) / area
        wc = 1.0 - wa - wb
        inv = wa / pz[ia] + wb / pz[ib] + wc / pz[ic]
        ok = (wa >= -1e-9) & (wb >= -1e-9) & (wc >= -1e-9) & (inv > 0)
        if not ok.any():
            continue
        d = np.where(ok, 1.0 / np.where(ok, inv, 1.0), np.inf).astype(np.float32)
        blk = zbuf[y0 : y1 + 1, x0 : x1 + 1]
        np.minimum(blk, d, out=blk)
    score[:] = 0.0
    mu, mv = max(edge_margin * width, 0.0), max(edge_margin * height, 0.0)
    corners_u = pu[F]
    corners_v = pv[F]
    inside = front & ((corners_u >= mu) & (corners_u <= width - mu) & (corners_v >= mv)
                      & (corners_v <= height - mv)).all(axis=1)
    A, B, Cc = V[a], V[b], V[c]
    n = np.cross(B - A, Cc - A)
    g = (A + B + Cc) / 3
    C = -np.asarray(R).T @ t
    inside &= np.einsum("ij,ij->i", n, C - g) > 0
    visible = inside.copy()
    for s in range(4):
        P = g if s == 0 else 0.4 * g + 0.6 * V[F[:, s - 1]]
        u, v, z = _project_points(P, brown, R, t)
        bx = np.clip((np.nan_to_num(u) / bs).astype(np.int64), 0, bw - 1)
        by = np.clip((np.nan_to_num(v) / bs).astype(np.int64), 0, bh - 1)
        visible &= z <= zbuf[by, bx] + depth_tol * z
    area = 0.5 * np.abs((corners_u[:, 1] - corners_u[:, 0]) * (corners_v[:, 2] - corners_v[:, 0])
                        - (corners_v[:, 1] - corners_v[:, 0]) * (corners_u[:, 2] - corners_u[:, 0]))
    score[visible] = np.maximum(area[visible], 1e-6)
    uv[visible] = np.stack([corners_u, corners_v], axis=2).reshape(-1, 6)[visible]
    return int(visible.sum())


def voxel_features(keys, bits, cnt, s1, s2, sv=None):
    m = len(keys)
    mask = (1 << bits) - 1
    ijk = np.stack([(keys >> (2 * bits)) & mask, (keys >> bits) & mask, keys & mask], 1)
    ncnt, ns1, ns2 = np.zeros(m), np.zeros((m, 3)), np.zeros((m, 6))
    nsv = np.zeros(m) if sv is not None else None
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                q = ijk + np.array([di, dj, dk])
                nk = (q[:, 0] << (2 * bits)) | (q[:, 1] << bits) | q[:, 2]
                j = np.minimum(np.searchsorted(keys, nk), m - 1)
                ok = keys[j] == nk
                ncnt[ok] += cnt[j[ok]]
                ns1[ok] += s1[j[ok]]
                ns2[ok] += s2[j[ok]]
                if sv is not None:
                    nsv[ok] += sv[j[ok]]
    mean = ns1 / ncnt[:, None]
    cov = np.empty((m, 3, 3))
    for (a, b), col in zip([(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)], ns2.T):
        cov[:, a, b] = cov[:, b, a] = col / ncnt - mean[:, a] * mean[:, b]
    w, v = np.linalg.eigh(cov)  # ascending
    w = np.maximum(w, 0.0)
    l1 = np.maximum(w[:, 2], 1e-12)
    feat = np.stack([ncnt, (w[:, 2] - w[:, 1]) / l1, (w[:, 1] - w[:, 0]) / l1, w[:, 0] / l1, np.zeros(m)], 1)
    normal = v[:, :, 0] * np.where(v[:, 2, 0] < 0, -1.0, 1.0)[:, None]
    few = ncnt < 4
    feat[few, 1:4] = (0.0, 0.0, 1.0)
    feat[:, 4] = 1.0 - np.abs(normal[:, 2])
    return feat, normal, (nsv / ncnt if sv is not None else None)


class VoxelFusion:
    """Voxel fusion of the depth maps of many stereo pairs (twin of the C++ ``VoxelFusion``).

    Each pair adds its points. A voxel keeps the sum of its points and colours,
    the number of points and the number of pairs with a point in it. ``result``
    returns the mean point of every voxel that at least ``min_support`` pairs
    support, counting the pairs of the voxels just above and below too.
    """

    BITS = 21

    def __init__(self, ox: float, oy: float, oz: float, cell: float):
        self.origin = np.array([ox, oy, oz], np.float64)
        self.cell = float(cell)
        self.parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    @property
    def pairs(self) -> int:
        return len(self.parts)

    @property
    def voxels(self) -> int:
        if not self.parts:
            return 0
        return int(len(np.unique(np.concatenate([p[0] for p in self.parts]))))

    def _keys(self, xyz):
        f = np.floor((xyz - self.origin) / self.cell)
        lim = (1 << self.BITS) - 1
        ok = np.all((f >= 0) & (f <= lim), axis=1)
        ijk = f[ok].astype(np.int64)
        return (ijk[:, 0] << (2 * self.BITS)) | (ijk[:, 1] << self.BITS) | ijk[:, 2], ok

    def add_points(self, xyz, rgb) -> int:
        xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
        rgb = np.asarray(rgb).reshape(-1, 3)
        keys, ok = self._keys(xyz)
        xyz, rgb = xyz[ok], rgb[ok].astype(np.float64)
        uk, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
        n = len(uk)
        sx = np.stack([np.bincount(inv, xyz[:, c], n) for c in range(3)], 1)
        sc = np.stack([np.bincount(inv, rgb[:, c], n) for c in range(3)], 1)
        self.parts.append((uk, sx, sc, cnt))
        return int(len(ok))

    def add_disparity(self, disp, rgb, vertical, intr, M, b) -> int:
        """Triangulate a disparity map (NaN = no match) and add its points as one pair.

        ``intr`` is (fx, fy, cx, cy, dc, tf) of the rectified left camera, with
        ``dc`` = c_left - c_right along the disparity axis and ``tf`` = -f *
        baseline; ``M`` and ``b`` take rectified left coordinates to the world.
        """
        fx, fy, cx, cy, dc, tf = (float(v) for v in intr)
        rows, cols = np.nonzero(np.isfinite(disp))
        den = disp[rows, cols].astype(np.float64) - dc
        good = den > 1e-3
        rows, cols, den = rows[good], cols[good], den[good]
        z = -tf / den
        Xr = np.stack([(cols - cx) / fx * z, (rows - cy) / fy * z, z], 1)
        X = Xr @ np.asarray(M, np.float64).T + np.asarray(b, np.float64)
        n = self.add_points(X, rgb[rows, cols])
        return n

    def result(self, min_support: int):
        if not self.parts:
            return np.zeros((0, 3)), np.zeros((0, 3), np.uint8), np.zeros(0, np.int32)
        keys = np.concatenate([p[0] for p in self.parts])
        uk, inv = np.unique(keys, return_inverse=True)
        n = len(uk)
        sx = np.stack([np.bincount(inv, np.concatenate([p[1][:, c] for p in self.parts]), n) for c in range(3)], 1)
        sc = np.stack([np.bincount(inv, np.concatenate([p[2][:, c] for p in self.parts]), n) for c in range(3)], 1)
        cnt = np.bincount(inv, np.concatenate([p[3] for p in self.parts]).astype(np.float64), n)
        pairs = np.bincount(inv, minlength=n).astype(np.int64)
        support = pairs.copy()
        zmask = (1 << self.BITS) - 1
        for dz in (-1, 1):
            z = (uk & zmask) + dz
            nk = (uk & ~zmask) | np.clip(z, 0, zmask)
            j = np.minimum(np.searchsorted(uk, nk), n - 1)
            hit = (z >= 0) & (z <= zmask) & (uk[j] == nk)
            support[hit] += pairs[j[hit]]
        keep = support >= min_support
        xyz = sx[keep] / cnt[keep, None]
        rgb = np.clip(np.floor(sc[keep] / cnt[keep, None] + 0.5), 0, 255).astype(np.uint8)
        return xyz, rgb, support[keep].astype(np.int32)


# --------------------------------------------------------------------------
# contour lines and polygons (same rules as cpp/vector/contour.cpp)


def _contour_point(g, ncols, key, level):
    node = key >> 1
    r, c = divmod(node, ncols)
    v0 = float(g.flat[node])
    if key & 1 == 0:
        v1 = float(g.flat[node + 1])
        return c + (level - v0) / (v1 - v0), float(r)
    v1 = float(g.flat[node + ncols])
    return float(c), r + (level - v0) / (v1 - v0)


def _contour_segments(g, level):
    nrows, ncols = g.shape
    v = np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]], axis=-1).astype(np.float32)
    ok = ~np.isnan(v).any(axis=-1)
    up = v >= level
    idx = (up * (1 << np.arange(4))).sum(axis=-1)
    rows, cols = np.nonzero(ok & (idx != 0) & (idx != 15))
    segs = []
    for r, c in zip(rows.tolist(), cols.tolist()):
        n0 = r * ncols + c
        u = up[r, c]
        key = (2 * n0, 2 * (n0 + 1) + 1, 2 * (n0 + ncols), 2 * n0 + 1)

        def add(e1, e2, u=u, key=key):
            segs.append((key[e1], key[e2]) if u[e1] else (key[e2], key[e1]))

        i = int(idx[r, c])
        if i in (5, 10):
            centre = 0.25 * float(np.float64(v[r, c]).sum())
            if (i == 5) == (centre >= level):
                add(0, 1)
                add(2, 3)
            else:
                add(3, 0)
                add(1, 2)
            continue
        e = [k for k in range(4) if u[k] != u[(k + 1) & 3]]
        add(e[0], e[1])
    return segs


def contour_lines(grid, levels):
    g = np.ascontiguousarray(grid, dtype=np.float32)
    ncols = g.shape[1]
    line_level, line_closed, offsets, pts = [], [], [0], []
    for k, level in enumerate(np.asarray(levels, np.float64).tolist()):
        segs = _contour_segments(g, level)
        start_of = {}
        for i, (a, _b) in enumerate(segs):
            start_of.setdefault(a, i)
        ends = {b for _a, b in segs}
        seen = [False] * len(segs)

        def walk(i, closed, k=k, level=level, segs=segs, start_of=start_of, seen=seen):
            line = []

            def push(p):
                if not line or abs(line[-1][0] - p[0]) >= 1e-12 or abs(line[-1][1] - p[1]) >= 1e-12:
                    line.append(p)

            first = last = i
            while i is not None and not seen[i]:
                seen[i] = True
                push(_contour_point(g, ncols, segs[i][0], level))
                last = i
                i = start_of.get(segs[i][1])
            push(_contour_point(g, ncols, segs[first][0] if closed else segs[last][1], level))
            if len(line) < 2:
                return
            line_level.append(k)
            line_closed.append(1 if closed else 0)
            pts.extend(line)
            offsets.append(len(pts))

        for i in range(len(segs)):
            if not seen[i] and segs[i][0] not in ends:
                walk(i, False)
        for i in range(len(segs)):
            if not seen[i]:
                walk(i, True)
    xy = np.asarray(pts, np.float64).reshape(-1, 2)
    return (np.asarray(line_level, np.int32), np.asarray(line_closed, np.uint8), np.asarray(offsets, np.int64), xy)


def _ring_edges(xy, ring_offsets):
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    ro = np.asarray(ring_offsets, np.int64)
    a, b = [], []
    for k in range(len(ro) - 1):
        idx = np.arange(ro[k], ro[k + 1])
        if len(idx):
            a.append(xy[idx])
            b.append(xy[np.roll(idx, -1)])
    if not a:
        return np.zeros((0, 2)), np.zeros((0, 2))
    return np.concatenate(a), np.concatenate(b)


def polygon_mask(xy, ring_offsets, x_left, y_top, res, nrows, ncols):
    p, q = _ring_edges(xy, ring_offsets)
    mask = np.zeros((nrows, ncols), np.uint8)
    for r in range(nrows):
        y = y_top - (r + 0.5) * res
        hit = (p[:, 1] > y) != (q[:, 1] > y)
        if not hit.any():
            continue
        x1, y1, x2, y2 = p[hit, 0], p[hit, 1], q[hit, 0], q[hit, 1]
        xs = np.sort(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
        for a, b in zip(xs[0::2], xs[1::2]):
            c0 = max(0, int(np.ceil((a - x_left) / res - 0.5)))
            c1 = min(ncols, int(np.ceil((b - x_left) / res - 0.5)))
            if c1 > c0:
                mask[r, c0:c1] = 1
    return mask


def points_in_polygon(points, xy, ring_offsets):
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    p, q = _ring_edges(xy, ring_offsets)
    inside = np.zeros(len(pts), bool)
    x, y = pts[:, 0], pts[:, 1]
    for (x1, y1), (x2, y2) in zip(p.tolist(), q.tolist()):
        hit = (y1 > y) != (y2 > y)
        if not hit.any():
            continue
        xi = x1 + (y[hit] - y1) * (x2 - x1) / (y2 - y1)
        sub = np.nonzero(hit)[0]
        inside[sub[x[hit] < xi]] ^= True
    return inside.astype(np.uint8)


# ---------------------------------------------------------------------------
# 3D drawing: ray casting and rendering of a mesh (reference versions)


class MeshRays:
    """Brute force twin of the compiled ``MeshBvh``: every ray is tested against every face."""

    def __init__(self, V, F):
        self.V = np.asarray(V, np.float64).reshape(-1, 3)
        self.F = np.asarray(F, np.int64).reshape(-1, 3)
        if len(self.F) and (self.F.min() < 0 or self.F.max() >= len(self.V)):
            raise ValueError("MeshBvh: face index out of range")
        self.A, self.B, self.C = (self.V[self.F[:, k]] for k in range(3))
        tri = np.stack([self.A, self.B, self.C], axis=1)
        self.lo, self.hi = tri.min(axis=1), tri.max(axis=1)

    @property
    def n_faces(self) -> int:
        return len(self.F)

    def intersect(self, origins, directions, tmin, tmax):
        O = np.asarray(origins, np.float64).reshape(-1, 3)  # noqa: E741
        D = np.asarray(directions, np.float64).reshape(-1, 3)
        n = len(O)
        t = np.full(n, np.nan)
        face = np.full(n, -1, np.int64)
        uv = np.full((n, 2), np.nan)
        if not len(self.F):
            return t, face, uv
        e1, e2 = self.B - self.A, self.C - self.A
        scale = np.sqrt(np.einsum("ij,ij->i", e1, e1) * np.einsum("ij,ij->i", e2, e2))
        for i in range(n):
            o, d = O[i], D[i]
            p = np.cross(d, e2)
            det = np.einsum("ij,ij->i", e1, p)
            ok = np.abs(det) > 1e-14 * scale
            with np.errstate(divide="ignore", invalid="ignore"):
                inv = 1.0 / det
                tv = o - self.A
                u = np.einsum("ij,ij->i", tv, p) * inv
                q = np.cross(tv, e1)
                v = (q @ d) * inv
                s = np.einsum("ij,ij->i", e2, q) * inv
            ok &= (u >= 0) & (u <= 1) & (v >= 0) & (u + v <= 1) & (s > tmin) & (s < tmax)
            if ok.any():
                k = np.nonzero(ok)[0]
                j = k[np.argmin(s[k])]
                t[i], face[i], uv[i] = s[j], j, (u[j], v[j])
        return t, face, uv

    def faces_near(self, point, radius):
        p = np.asarray(point, np.float64).reshape(3)
        near = np.all((p >= self.lo - radius) & (p <= self.hi + radius), axis=1)
        return np.nonzero(near)[0].astype(np.int64)


def _sample_page(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.clip(u * w - 0.5, 0, w - 1)
    y = np.clip((1.0 - v) * h - 0.5, 0, h - 1)
    x0, y0 = x.astype(np.int64), y.astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    im = img.astype(np.float64)
    return (im[y0, x0] * (1 - fx) + im[y0, x1] * fx) * (1 - fy) + (im[y1, x0] * (1 - fx) + im[y1, x1] * fx) * fy


def _clip_near(c: np.ndarray, near: float) -> np.ndarray:
    """Corners (n, 5: x, y, z, u, v) of a triangle clipped to z >= near."""
    out = []
    for i in range(3):
        a, b = c[i], c[(i + 1) % 3]
        if a[2] >= near:
            out.append(a)
        if (a[2] >= near) != (b[2] >= near):
            out.append(a + (near - a[2]) / (b[2] - a[2]) * (b - a))
    return np.array(out).reshape(-1, 5)


def render_mesh(V, F, uv, page, pages, face_rgb, cam, R, f, cx, cy, near_z, background, width, height):
    """Twin of the compiled ``render_mesh``: one face at a time, same rules (pixel centres at i + 0.5)."""
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    R = np.asarray(R, np.float64).reshape(3, 3)
    W, H = int(width), int(height)
    rgb = np.empty((H, W, 3), np.uint8)
    rgb[:] = np.asarray(background, np.uint8)
    depth = np.full((H, W), np.inf, np.float32)
    face = np.full((H, W), -1, np.int32)
    cams = (V - np.asarray(cam, np.float64)) @ R.T
    for fi in range(len(F)):
        c = np.zeros((3, 5))
        c[:, :3] = cams[F[fi]]
        if uv is not None:
            c[:, 3:] = uv[fi]
        poly = _clip_near(c, near_z)
        textured = uv is not None and page is not None and 0 <= page[fi] < len(pages)
        flat = np.array([200.0, 200.0, 200.0]) if face_rgb is None else np.asarray(face_rgb[fi], np.float64)
        shade = 1.0
        if not textured:
            A, B, C = V[F[fi]]
            n = np.cross(B - A, C - A)
            ln = np.linalg.norm(n)
            shade = 0.45 + 0.55 * (abs(n @ R[2]) / ln if ln > 0 else 1.0)
        for s in range(len(poly) - 2):
            q = poly[[0, s + 1, s + 2]]
            iz = 1.0 / q[:, 2]
            sx = f * q[:, 0] * iz + cx
            sy = f * q[:, 1] * iz + cy
            area = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sx[2] - sx[0]) * (sy[1] - sy[0])
            if abs(area) < 1e-12:
                continue
            c0 = max(0, int(np.ceil(sx.min() - 0.5)))
            c1 = min(W - 1, int(np.floor(sx.max() - 0.5)))
            r0 = max(0, int(np.ceil(sy.min() - 0.5)))
            r1 = min(H - 1, int(np.floor(sy.max() - 0.5)))
            if c0 > c1 or r0 > r1:
                continue
            py, px = np.mgrid[r0:r1 + 1, c0:c1 + 1]
            px = px.ravel() + 0.5
            py = py.ravel() + 0.5
            w0 = ((sx[1] - px) * (sy[2] - py) - (sx[2] - px) * (sy[1] - py)) / area
            w1 = ((sx[2] - px) * (sy[0] - py) - (sx[0] - px) * (sy[2] - py)) / area
            w2 = 1.0 - w0 - w1
            ins = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            if not ins.any():
                continue
            w0, w1, w2 = w0[ins], w1[ins], w2[ins]
            yy = (py[ins] - 0.5).astype(np.int64)
            xx = (px[ins] - 0.5).astype(np.int64)
            izp = w0 * iz[0] + w1 * iz[1] + w2 * iz[2]
            z = (1.0 / izp).astype(np.float32)
            nearer = z < depth[yy, xx]
            if not nearer.any():
                continue
            yy, xx, z, izp = yy[nearer], xx[nearer], z[nearer], izp[nearer]
            w0, w1, w2 = w0[nearer], w1[nearer], w2[nearer]
            depth[yy, xx] = z
            face[yy, xx] = fi
            if textured:
                u = (w0 * q[0, 3] * iz[0] + w1 * q[1, 3] * iz[1] + w2 * q[2, 3] * iz[2]) / izp
                v = (w0 * q[0, 4] * iz[0] + w1 * q[1, 4] * iz[1] + w2 * q[2, 4] * iz[2]) / izp
                col = _sample_page(pages[page[fi]], u, v)
            else:
                col = np.broadcast_to(flat * shade, (len(z), 3))
            rgb[yy, xx] = np.clip(np.round(col), 0, 255).astype(np.uint8)
    return rgb, depth, face


# ---------------------------------------------------------------------------
# plane segmentation (twin of cpp/cloud/planes.cpp)


def _canonical(v: np.ndarray) -> np.ndarray:
    """Normals with z >= 0 (then y >= 0, then x >= 0 where the earlier ones are zero)."""
    v = np.array(v, np.float64, copy=True).reshape(-1, 3)
    eps = 1e-12
    flip = (v[:, 2] < -eps) | ((np.abs(v[:, 2]) <= eps) & ((v[:, 1] < -eps) | ((np.abs(v[:, 1]) <= eps)
                                                                            & (v[:, 0] < 0))))
    v[flip] *= -1
    return v


def radius_neighbours(xyz, radius):
    """CSR ``(offsets, index)`` of the points within ``radius`` of every point, in the kernel's order."""
    xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
    n = len(xyz)
    if n == 0:
        return np.zeros(1, np.int64), np.zeros(0, np.int64)
    c = np.floor(xyz / radius).astype(np.int64)
    lo = c.min(axis=0)
    ny = int(c[:, 1].max() - lo[1] + 3)
    nz = int(c[:, 2].max() - lo[2] + 3)
    key = ((c[:, 0] - lo[0] + 1) * ny + (c[:, 1] - lo[1] + 1)) * nz + (c[:, 2] - lo[2] + 1)
    order = np.argsort(key, kind="stable")
    sk = key[order]
    r2 = radius * radius
    parts_i, parts_j, parts_o = [], [], []
    o = 0
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                k = key + (dx * ny + dy) * nz + dz
                a = np.searchsorted(sk, k, "left")
                cnt = np.searchsorted(sk, k, "right") - a
                tot = int(cnt.sum())
                if tot:
                    i = np.repeat(np.arange(n), cnt)
                    pos = np.repeat(a, cnt) + (np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt))
                    j = order[pos]
                    e = xyz[j] - xyz[i]
                    keep = e[:, 0] * e[:, 0] + e[:, 1] * e[:, 1] + e[:, 2] * e[:, 2] <= r2
                    parts_i.append(i[keep])
                    parts_j.append(j[keep])
                    parts_o.append(np.full(int(keep.sum()), o, np.int64))
                o += 1
    ii, jj, oo = np.concatenate(parts_i), np.concatenate(parts_j), np.concatenate(parts_o)
    srt = np.lexsort((jj, oo, ii))
    offsets = np.zeros(n + 1, np.int64)
    offsets[1:] = np.cumsum(np.bincount(ii, minlength=n))
    return offsets, jj[srt]


def point_normals(xyz, offsets, index):
    """Normal (canonical sign) and curvature of every point from its neighbours."""
    xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
    n = len(xyz)
    normal = np.zeros((n, 3))
    curv = np.ones(n)
    m = np.diff(offsets)
    ok = m >= 3
    if not ok.any() or len(index) == 0:
        return normal, curv
    owner = np.repeat(np.arange(n), m)
    P = xyz[index]
    sums = np.zeros((n, 3))
    np.add.at(sums, owner, P)
    c = sums / np.maximum(m, 1)[:, None]
    E = P - c[owner]
    A = np.zeros((n, 3, 3))
    np.add.at(A, owner, E[:, :, None] * E[:, None, :])
    A /= np.maximum(m, 1)[:, None, None]
    w, V = np.linalg.eigh(A[ok])
    normal[ok] = _canonical(V[:, :, 0])
    s = w.sum(axis=1)
    curv[ok] = np.where(s > 0, np.maximum(w[:, 0], 0) / np.where(s > 0, s, 1), 1.0)
    return normal, curv


def _fit(cnt, s1, s2):
    c = s1 / cnt
    A = np.array([[s2[0] / cnt - c[0] * c[0], s2[1] / cnt - c[0] * c[1], s2[2] / cnt - c[0] * c[2]],
                  [0.0, s2[3] / cnt - c[1] * c[1], s2[4] / cnt - c[1] * c[2]],
                  [0.0, 0.0, s2[5] / cnt - c[2] * c[2]]])
    A[1, 0], A[2, 0], A[2, 1] = A[0, 1], A[0, 2], A[1, 2]
    _, V = np.linalg.eigh(A)
    return c, _canonical(V[:, 0])[0]


def segment_planes(xyz, radius, max_angle, max_dist, min_points):
    """Region growing plane segmentation; see :func:`topolux.accel.segment_planes`."""
    xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
    n = len(xyz)
    labels = np.full(n, -1, np.int32)
    offsets, index = radius_neighbours(xyz, radius)
    normal, curv = point_normals(xyz, offsets, index)
    valid = (np.diff(offsets) >= 3) & np.any(normal != 0, axis=1)
    rank = np.floor(curv * 1e9 + 0.5).astype(np.int64)
    order = np.argsort(rank, kind="stable")
    cos_max = np.cos(max_angle)
    visited = np.zeros(n, bool)
    planes = []
    pts, nrm, off, idx = xyz.tolist(), normal.tolist(), offsets.tolist(), index.tolist()
    vld = valid.tolist()
    for s in order.tolist():
        if visited[s] or not vld[s]:
            continue
        visited[s] = True
        region = [s]
        p = pts[s]
        cnt = 1.0
        s1 = np.array(p, np.float64)
        s2 = np.array([p[0] * p[0], p[0] * p[1], p[0] * p[2], p[1] * p[1], p[1] * p[2], p[2] * p[2]])
        c = list(p)
        pn = nrm[s]
        refit = 8
        q = 0
        while q < len(region):
            i = region[q]
            q += 1
            for k in range(off[i], off[i + 1]):
                j = idx[k]
                if visited[j] or not vld[j]:
                    continue
                nj = nrm[j]
                if abs(nj[0] * pn[0] + nj[1] * pn[1] + nj[2] * pn[2]) < cos_max:
                    continue
                pj = pts[j]
                if abs((pj[0] - c[0]) * pn[0] + (pj[1] - c[1]) * pn[1] + (pj[2] - c[2]) * pn[2]) > max_dist:
                    continue
                visited[j] = True
                region.append(j)
                cnt += 1.0
                s1 += pj
                s2 += (pj[0] * pj[0], pj[0] * pj[1], pj[0] * pj[2], pj[1] * pj[1], pj[1] * pj[2], pj[2] * pj[2])
                if len(region) >= refit:
                    cc, nn = _fit(cnt, s1, s2)
                    c, pn = cc.tolist(), nn.tolist()
                    refit *= 2
        if len(region) < min_points:
            visited[region[1:]] = False
            continue
        cc, nn = _fit(cnt, s1, s2)
        labels[region] = len(planes)
        planes.append([nn[0], nn[1], nn[2], -float(nn @ cc)])
    return labels, np.asarray(planes, np.float64).reshape(-1, 4), normal, curv


# --- census semi-global matching (twin of cpp/dense/sgm_kernels.cuh) ------------------------------------

SGM_DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))
SGM_INVALID = -32768
_SGM_BIG = 1 << 28


def _popcount64(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.uint64, copy=True)
    v -= (v >> np.uint64(1)) & np.uint64(0x5555555555555555)
    v = (v & np.uint64(0x3333333333333333)) + ((v >> np.uint64(2)) & np.uint64(0x3333333333333333))
    v = (v + (v >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((v * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int32)


def census(img: np.ndarray, rx: int = 4, ry: int = 3) -> np.ndarray:
    """9 x 7 census codes (uint64): one bit per neighbour, set when it is darker than the centre."""
    img = np.asarray(img, np.uint8)
    h, w = img.shape
    pad = np.pad(img, ((ry, ry), (rx, rx)), mode="edge")
    out = np.zeros((h, w), np.uint64)
    for dy in range(-ry, ry + 1):
        for dx in range(-rx, rx + 1):
            if dx == 0 and dy == 0:
                continue
            nb = pad[ry + dy:ry + dy + h, rx + dx:rx + dx + w]
            out = (out << np.uint64(1)) | (nb < img).astype(np.uint64)
    return out


def sgm_costs(cl: np.ndarray, cr: np.ndarray, dmin: int, nd: int, box: int = 2) -> np.ndarray:
    """(h, w, nd) census Hamming costs summed over a (2 box + 1) square window, border extended."""
    h, w = cl.shape
    c = np.full((h, w, nd), 64, np.int32)
    x = np.arange(w)
    for d in range(nd):
        xr = x - dmin - d
        ok = (xr >= 0) & (xr < w)
        if ok.any():
            c[:, ok, d] = _popcount64(cl[:, ok] ^ cr[:, xr[ok]])
    if box:
        p = np.pad(c, ((0, 0), (box, box), (0, 0)), mode="edge")
        c = sum(p[:, k:k + w] for k in range(2 * box + 1))
        p = np.pad(c, ((box, box), (0, 0), (0, 0)), mode="edge")
        c = sum(p[k:k + h] for k in range(2 * box + 1))
    return c.astype(np.int32)


def _sgm_step(cost: np.ndarray, prev: np.ndarray, p1: int, p2: int) -> np.ndarray:
    big = np.full(prev.shape[:-1] + (1,), _SGM_BIG, np.int64)
    pv = prev.astype(np.int64)
    left = np.concatenate([big, pv[..., :-1]], axis=-1)
    right = np.concatenate([pv[..., 1:], big], axis=-1)
    mp = pv.min(axis=-1, keepdims=True)
    m = np.minimum(np.minimum(pv, left + p1), np.minimum(right + p1, mp + p2))
    return (cost + m - mp).astype(np.int32)


def sgm_direction(cost: np.ndarray, dx: int, dy: int, p1: int, p2: int) -> np.ndarray:
    """Path costs L of one direction over the (h, w, nd) cost volume."""
    h, w = cost.shape[:2]
    L = np.empty_like(cost)
    prev = None
    if dy == 0:
        for x in (range(w) if dx > 0 else range(w - 1, -1, -1)):
            L[:, x] = cost[:, x] if prev is None else _sgm_step(cost[:, x], prev, p1, p2)
            prev = L[:, x]
        return L
    for y in (range(h) if dy > 0 else range(h - 1, -1, -1)):
        if prev is None:
            L[y] = cost[y]
        else:
            cur = cost[y].copy()
            if dx == 0:
                cur = _sgm_step(cost[y], prev, p1, p2)
            elif dx > 0:
                cur[1:] = _sgm_step(cost[y, 1:], prev[:-1], p1, p2)
            else:
                cur[:-1] = _sgm_step(cost[y, :-1], prev[1:], p1, p2)
            L[y] = cur
        prev = L[y]
    return L


def sgm_wta(total: np.ndarray, dmin: int, uniqueness: int) -> tuple[np.ndarray, np.ndarray]:
    """Left winners: (disparity in 1/16 pixel, whole-pixel disparity), SGM_INVALID where not unique."""
    nd = total.shape[-1]
    best = total.argmin(axis=-1)
    bv = np.take_along_axis(total, best[..., None], axis=-1)[..., 0].astype(np.int64)
    near = np.abs(np.arange(nd)[None, None, :] - best[..., None]) <= 1
    second = np.where(near, _SGM_BIG, total).min(axis=-1).astype(np.int64)
    ambiguous = (second < _SGM_BIG) & (second * (100 - uniqueness) < bv * 100)
    disp = (dmin + best).astype(np.int64) * 16
    inner = (best > 0) & (best < nd - 1)
    sm = np.take_along_axis(total, np.clip(best - 1, 0, nd - 1)[..., None], axis=-1)[..., 0].astype(np.int64)
    sp = np.take_along_axis(total, np.clip(best + 1, 0, nd - 1)[..., None], axis=-1)[..., 0].astype(np.int64)
    den = np.maximum(sm + sp - 2 * bv, 1)
    a = (sm - sp) * 16 + den
    b = den * 2
    frac = np.where(a >= 0, a // b, -((-a) // b))  # C division truncates toward zero
    disp = np.where(inner, disp + frac, disp)
    dint = (dmin + best).astype(np.int64)
    return np.where(ambiguous, SGM_INVALID, disp), np.where(ambiguous, SGM_INVALID, dint)


def sgm_wta_right(total: np.ndarray, dmin: int) -> np.ndarray:
    """Right winners along the diagonal of the summed volume (whole pixels)."""
    h, w, nd = total.shape
    rv = np.full((h, w, nd), _SGM_BIG, np.int64)
    xr = np.arange(w)
    for d in range(nd):
        x = xr + dmin + d
        ok = (x >= 0) & (x < w)
        rv[:, ok, d] = total[:, x[ok], d]
    rbest = rv.argmin(axis=-1)
    rmin = np.take_along_axis(rv, rbest[..., None], axis=-1)[..., 0]
    return np.where(rmin >= _SGM_BIG, SGM_INVALID, dmin + rbest)


def sgm_lr(disp: np.ndarray, dint: np.ndarray, dright: np.ndarray, max_diff: int) -> np.ndarray:
    """Left-right check: clears disparities whose right pixel points back elsewhere."""
    h, w = disp.shape
    valid = disp != SGM_INVALID
    xm = np.arange(w)[None, :] - dint
    inside = (xm >= 0) & (xm < w)
    rows = np.broadcast_to(np.arange(h)[:, None], (h, w))
    dr = np.where(inside, dright[rows, np.clip(xm, 0, w - 1)], SGM_INVALID)
    bad = valid & (~inside | (dr == SGM_INVALID) | (np.abs(dr - dint) > max_diff))
    return np.where(bad, SGM_INVALID, disp)


def census_sgm(left: np.ndarray, right: np.ndarray, dmin: int, nd: int, p1: int, p2: int, uniqueness: int,
               max_diff: int) -> np.ndarray:
    """Disparity in 1/16 pixel (int16, -32768 where invalid), same as the C++ and CUDA kernels."""
    left = np.asarray(left, np.uint8)
    right = np.asarray(right, np.uint8)
    if left.shape != right.shape:
        raise ValueError("census_sgm: images differ in size")
    if not 1 <= nd <= 512:
        raise ValueError("census_sgm: nd must be in 1..512")
    if (25 * 64 + p2) * 8 > 65535 or p1 < 0 or p2 < 0:
        raise ValueError("census_sgm: penalties too large for 16-bit sums")
    cost = sgm_costs(census(left), census(right), int(dmin), int(nd))
    total = np.zeros_like(cost)
    for dx, dy in SGM_DIRECTIONS:
        total += sgm_direction(cost, dx, dy, p1, p2)
    disp, dint = sgm_wta(total, dmin, uniqueness)
    return sgm_lr(disp, dint, sgm_wta_right(total, dmin), max_diff).astype(np.int16)


def octree_levels(cells: np.ndarray, max_depth: int) -> np.ndarray:
    """COPC octree level of each point; see :func:`topolux.accel.octree_levels`."""
    if not 0 <= max_depth <= 14:
        raise ValueError("octree_levels: max_depth must be in 0..14")
    cells = np.asarray(cells, np.int64).reshape(-1, 3)
    level = np.full(len(cells), max_depth, np.uint8)
    left = np.arange(len(cells))
    for lev in range(max_depth):
        if not len(left):
            break
        c = cells[left] >> (max_depth - lev)
        key = (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]
        _, first = np.unique(key, return_index=True)  # first index = earliest point in claim order
        level[left[first]] = lev
        keep = np.ones(len(left), bool)
        keep[first] = False
        left = left[keep]
    return level


def _query_chunks(n_query, n_ref, budget=2**26):
    step = max(1, budget // max(8 * n_ref, 1))
    for s in range(0, n_query, step):
        yield s, min(n_query, s + step)


def nearest_distances(ref, query, cell, max_dist):
    """Brute force nearest reference point; see :func:`topolux.accel.nearest_distances`."""
    ref = np.asarray(ref, np.float64).reshape(-1, 3)
    query = np.asarray(query, np.float64).reshape(-1, 3)
    dist = np.full(len(query), np.nan)
    index = np.full(len(query), -1, np.int64)
    if not len(ref):
        return dist, index
    for s, e in _query_chunks(len(query), len(ref)):
        d2 = ((query[s:e, None, :] - ref[None, :, :]) ** 2).sum(axis=2)
        j = np.argmin(d2, axis=1)
        d = np.sqrt(d2[np.arange(e - s), j])
        ok = d <= max_dist
        dist[s:e][ok] = d[ok]
        index[s:e][ok] = j[ok]
    return dist, index


def normals_at(pts, core, radius):
    """PCA normals of the points around core points; see :func:`topolux.accel.normals_at`."""
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    core = np.asarray(core, np.float64).reshape(-1, 3)
    normal = np.zeros((len(core), 3))
    count = np.zeros(len(core), np.int32)
    for s, e in _query_chunks(len(core), len(pts)):
        for i in range(s, e):
            d = pts - core[i]
            d = d[(d * d).sum(axis=1) <= radius * radius]
            count[i] = len(d)
            if len(d) < 3:
                continue
            w, v = np.linalg.eigh(np.cov(d.T, bias=True))
            nv = v[:, 0] / np.linalg.norm(v[:, 0])
            normal[i] = -nv if nv[2] < 0 else nv
    return normal, count


def cylinder_stats(pts, core, normal, radius, half_length):
    """Points in a cylinder along each normal; see :func:`topolux.accel.cylinder_stats`."""
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    core = np.asarray(core, np.float64).reshape(-1, 3)
    normal = np.asarray(normal, np.float64).reshape(-1, 3)
    count = np.zeros(len(core), np.int32)
    mean = np.full(len(core), np.nan)
    stdev = np.full(len(core), np.nan)
    for i in range(len(core)):
        if not normal[i].any():
            continue
        d = pts - core[i]
        along = d @ normal[i]
        keep = (np.abs(along) <= half_length) & ((d * d).sum(axis=1) - along * along <= radius * radius)
        a = along[keep]
        count[i] = len(a)
        if len(a):
            mean[i] = a.mean()
            stdev[i] = a.std(ddof=1) if len(a) > 1 else 0.0
    return count, mean, stdev

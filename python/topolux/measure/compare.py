"""Distances between two point clouds, for change detection and accuracy checks.

Two methods:

``c2c``
    Cloud to cloud: the distance from every point of the compared cloud to the
    nearest point of the reference. Unsigned; quick and simple, but it grows
    with the spacing of the reference and with noise.
``m3c2``
    Multiscale model to model distance (Lague, Brodu and Leroux, 2013): normals
    are fitted to the reference around core points, and both clouds are
    averaged inside a cylinder along each normal. The distance is signed
    (positive where the compared cloud lies on the side the normal points to,
    upwards for ground) and comes with a level of detection at 95 %, so a
    change smaller than the noise is reported as not significant.

Neither cloud is loaded at once: both are sorted into tiles on the ground plan
(:class:`~topolux.io.cloudsource.Buckets`), and a tile is compared with the
reference points around it, so any size runs within the memory budget. The
result is a PLY of the points (C2C) or core points (M3C2) with the distance as
a scalar property and as a colour ramp, and a JSON summary.

Clouds are PLY, LAS or LAZ files. A PLY written by Topolux holds coordinates
relative to an ``offset`` comment, which is added back; LAS and LAZ hold true
coordinates. Both clouds must be in the same coordinate system.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from topolux import accel
from topolux.core import memory
from topolux.io.cloudsource import Buckets, PointSource, read_region

log = logging.getLogger(__name__)

# working bytes per point of a tile: xyz (24), the voxel grid's keys and order (16),
# results (16) and temporaries
TILE_BYTES_PER_POINT = 120
SAMPLE_VALUES = 2_000_000
HISTOGRAM_BINS = 50


@dataclass
class CompareSettings:
    method: str = "c2c"            # "c2c" or "m3c2"
    max_distance: float = 5.0      # metres; C2C: farther points get no distance; M3C2: cylinder half length
    normal_radius: float = 0.0     # M3C2: radius of the normal fit (0: 4 x the reference spacing)
    cylinder_radius: float = 0.0   # M3C2: radius of the cylinder (0: 2 x the reference spacing)
    core_spacing: float = 0.0      # M3C2: spacing of the core points (0: the cylinder radius)
    registration_error: float = 0.0  # M3C2: metres added to the level of detection


@dataclass
class _Cloud:
    source: PointSource
    shift: np.ndarray  # add to the file's coordinates for true coordinates
    crs: str | None
    path: Path


def _header_comments(path: Path) -> dict:
    out: dict[str, str] = {}
    with open(path, "rb") as fh:
        if fh.read(3) != b"ply":
            return out
        fh.seek(0)
        head = fh.read(65536).decode("latin-1", "replace")
    for ln in head.splitlines():
        if ln.startswith("end_header"):
            break
        if ln.startswith("comment "):
            key, _, val = ln[8:].strip().partition(" ")
            out[key] = val.strip()
    return out


def open_cloud(path) -> _Cloud:
    path = Path(path)
    src = PointSource.open(path)
    com = _header_comments(path)
    shift = np.zeros(3)
    if "offset" in com:
        vals = com["offset"].split()
        if len(vals) >= 3:
            shift = np.array([float(v) for v in vals[:3]])
    else:
        side = path.parent / f"{path.stem}_offset.xyz"
        if side.exists():
            shift = np.array([float(v) for v in side.read_text().split()[:3]])
    return _Cloud(src, shift, com.get("crs"), path)


def _spacing(cloud: _Cloud, lo, hi) -> float:
    """Typical distance between neighbouring points, measured in a small patch read at full density."""
    xyz = cloud.source.sample(20_000) + cloud.shift
    span = np.maximum(hi - lo, 1e-6)
    guess = max(float(span[0] * span[1] / max(cloud.source.n, 1)) ** 0.5, 1e-4)
    if len(xyz) < 10:
        return guess
    # density around the middle of the sample, scaled to the whole cloud
    mid = np.median(xyz, axis=0)
    d2 = ((xyz[:, :2] - mid[:2]) ** 2).sum(axis=1)
    r2 = float(np.partition(d2, min(200, len(d2) - 1))[min(200, len(d2) - 1)])
    full = 200.0 / max(math.pi * r2, 1e-12) * (cloud.source.n / len(xyz))
    half = 0.5 * (20_000.0 / full) ** 0.5
    box = (mid[0] - half, mid[1] - half, mid[0] + half, mid[1] + half)
    pts, _ = read_region(cloud.source, box, offset=cloud.shift)
    if len(pts) < 10:
        return guess
    pts = pts - mid
    picks = np.arange(0, len(pts), max(1, len(pts) // 2000))
    d, _ = accel.nearest_distances(np.delete(pts, picks, axis=0), pts[picks], max(half / 50, 1e-4), np.inf)
    d = d[np.isfinite(d) & (d > 0)]
    return max(float(np.median(d)), 1e-4) if len(d) else guess


class _Writer:
    """Results of each tile kept on disk until the colour range is known."""

    def __init__(self, folder: Path, names):
        self.folder = folder
        self.names = list(names)
        self.parts: list[Path] = []

    def add(self, xyz: np.ndarray, cols: dict[str, np.ndarray]) -> None:
        if not len(xyz):
            return
        p = self.folder / f"part{len(self.parts)}.npz"
        np.savez(p, xyz=xyz.astype(np.float64), **{k: np.asarray(cols[k]) for k in self.names})
        self.parts.append(p)

    def iterate(self):
        for p in self.parts:
            with np.load(p) as d:
                yield d["xyz"], {k: d[k] for k in self.names}


def _ramp(v: np.ndarray, limit: float) -> np.ndarray:
    """Blue (negative) through white to red (positive); grey where there is no value."""
    t = np.clip(np.nan_to_num(v / max(limit, 1e-9), nan=0.0), -1.0, 1.0)
    rgb = np.empty((len(v), 3), np.float64)
    pos = t >= 0
    rgb[pos] = np.stack([np.ones(pos.sum()), 1 - t[pos], 1 - t[pos]], axis=1)
    rgb[~pos] = np.stack([1 + t[~pos], 1 + t[~pos], np.ones((~pos).sum())], axis=1)
    out = np.round(rgb * 255).astype(np.uint8)
    out[~np.isfinite(v)] = 128
    return out


def _ramp_unsigned(v: np.ndarray, limit: float) -> np.ndarray:
    """White (no distance) to red (``limit`` or more); grey where there is no value."""
    t = np.clip(np.nan_to_num(v / max(limit, 1e-9), nan=0.0), 0.0, 1.0)
    out = np.round(np.stack([np.ones_like(t), 1 - t, 1 - t], axis=1) * 255).astype(np.uint8)
    out[~np.isfinite(v)] = 128
    return out


class _Stats:
    def __init__(self):
        self.n = 0
        self.missing = 0
        self.s = 0.0
        self.ss = 0.0
        self.lo = math.inf
        self.hi = -math.inf
        self.sample: list[np.ndarray] = []

    def add(self, v: np.ndarray, total: int) -> None:
        ok = v[np.isfinite(v)]
        self.missing += len(v) - len(ok)
        if not len(ok):
            return
        self.n += len(ok)
        self.s += float(ok.sum())
        self.ss += float((ok.astype(np.float64) ** 2).sum())
        self.lo = min(self.lo, float(ok.min()))
        self.hi = max(self.hi, float(ok.max()))
        keep = max(1, int(round(len(ok) * SAMPLE_VALUES / max(total, 1))))
        self.sample.append(ok[np.linspace(0, len(ok) - 1, min(keep, len(ok))).astype(np.int64)])

    def summary(self) -> dict:
        if not self.n:
            return {"count": 0, "without_value": self.missing}
        mean = self.s / self.n
        var = max(self.ss / self.n - mean * mean, 0.0)
        smp = np.concatenate(self.sample)
        pct = np.percentile(smp, [5, 25, 50, 75, 95])
        hist, edges = np.histogram(smp, bins=HISTOGRAM_BINS, range=(self.lo, self.hi) if self.hi > self.lo else None)
        scale = self.n / max(len(smp), 1)
        return {
            "count": self.n, "without_value": self.missing, "mean": mean, "std": var ** 0.5,
            "rms": (self.ss / self.n) ** 0.5, "min": self.lo, "max": self.hi,
            "p5": float(pct[0]), "p25": float(pct[1]), "median": float(pct[2]), "p75": float(pct[3]),
            "p95": float(pct[4]),
            "histogram": {"edges": [float(e) for e in edges],
                          "counts": [int(round(c * scale)) for c in hist]},
        }


def _voxel_first(xyz: np.ndarray, cell: float) -> np.ndarray:
    """One point per voxel of side ``cell`` (the first in file order)."""
    if not len(xyz):
        return xyz
    c = np.floor(xyz / cell).astype(np.int64)
    c -= c.min(axis=0)
    dims = c.max(axis=0) + 1
    key = (c[:, 0] * dims[1] + c[:, 1]) * dims[2] + c[:, 2]
    _, first = np.unique(key, return_index=True)
    return xyz[np.sort(first)]


def compare(cloud_path, reference_path, out_dir=None, settings: CompareSettings | None = None,
            workdir=None) -> dict:
    """Compare a point cloud with a reference; returns the summary (also written as ``summary.json``)."""
    st = settings or CompareSettings()
    if st.method not in ("c2c", "m3c2"):
        raise ValueError(f"unknown method {st.method!r}: use c2c or m3c2")
    if not st.max_distance > 0:
        raise ValueError("the maximum distance must be positive")
    cmp_ = open_cloud(cloud_path)
    ref = open_cloud(reference_path)
    if cmp_.crs and ref.crs and cmp_.crs != ref.crs:
        raise ValueError(f"the clouds are in different coordinate systems ({cmp_.crs} and {ref.crs})")
    out = Path(out_dir) if out_dir else cmp_.path.parent / f"{cmp_.path.stem}_vs_{ref.path.stem}"
    out.mkdir(parents=True, exist_ok=True)

    clo, chi = (b + cmp_.shift for b in cmp_.source.bounds())
    rlo, rhi = (b + ref.shift for b in ref.source.bounds())
    if not (np.isfinite(clo).all() and np.isfinite(rlo).all()):
        raise ValueError("one of the clouds has no points")
    if np.any(np.minimum(chi, rhi)[:2] < np.maximum(clo, rlo)[:2] - st.max_distance):
        raise ValueError("the clouds do not overlap; check that both are in the same coordinate system")
    origin = np.floor(np.minimum(clo, rlo))

    spacing = _spacing(ref, rlo, rhi)
    if st.method == "m3c2":
        cyl = st.cylinder_radius or 2.0 * spacing
        nrad = st.normal_radius or 4.0 * spacing
        core = st.core_spacing or cyl
        half = st.max_distance
        halo = max(nrad, math.hypot(cyl, half))
    else:
        halo = st.max_distance
    # tiles on the ground plan, sized so a tile and its neighbours fit half of the budget
    lo2 = np.minimum(clo, rlo)[:2]
    hi2 = np.maximum(chi, rhi)[:2]
    area = float(max(np.prod(np.maximum(hi2 - lo2, 1e-6)), 1e-6))
    density = (cmp_.source.n + ref.source.n) / area
    fit = memory.count_for(TILE_BYTES_PER_POINT, 0.5, minimum=10_000)
    side = (fit / (9.0 * density)) ** 0.5
    if side < halo:
        log.warning("compare: tiles of %.1f m would fit the memory budget, but the search reaches %.1f m; "
                    "using %.1f m tiles", side, halo, halo)
        side = halo
    side = min(side, float(max(hi2 - lo2)) + 1.0)
    nx = int((hi2[0] - lo2[0]) // side) + 1
    ny = int((hi2[1] - lo2[1]) // side) + 1

    def tile_key(shift):
        def key(xyz):
            p = xyz[:, :2] + shift[:2]
            ix = np.floor((p[:, 0] - lo2[0]) / side).astype(np.int64)
            iy = np.floor((p[:, 1] - lo2[1]) / side).astype(np.int64)
            ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & np.isfinite(xyz).all(axis=1)
            return np.where(ok, iy * nx + ix, -1)
        return key

    tmp = Path(tempfile.mkdtemp(prefix="topolux_compare_", dir=workdir))
    try:
        stats = _Stats()
        if st.method == "c2c":
            names = ["distance"]
        else:
            names = ["distance", "lod95", "significant", "n_reference", "n_compared", "nx", "ny", "nz"]
        writer = _Writer(tmp, names)
        log.info("compare (%s): %d points against %d reference points, %d x %d tiles of %.1f m", st.method,
                 cmp_.source.n, ref.source.n, nx, ny, side)
        with Buckets(cmp_.source, tile_key(cmp_.shift), nx * ny, workdir=tmp) as cb, \
                Buckets(ref.source, tile_key(ref.shift), nx * ny, workdir=tmp) as rb:
            total = cmp_.source.n if st.method == "c2c" else 0
            for t in range(nx * ny):
                if not cb.size(t):
                    continue
                ix, iy = t % nx, t // nx
                near = [jy * nx + jx for jy in range(max(0, iy - 1), min(ny, iy + 2))
                        for jx in range(max(0, ix - 1), min(nx, ix + 2))]
                q, _ = cb.get([t])
                q = q + (cmp_.shift - origin)
                r, _ = rb.get(near)
                r = r + (ref.shift - origin)
                x0, y0 = lo2 - origin[:2] + np.array([ix, iy]) * side
                inside = ((r[:, 0] >= x0 - halo) & (r[:, 0] <= x0 + side + halo)
                          & (r[:, 1] >= y0 - halo) & (r[:, 1] <= y0 + side + halo))
                r = r[inside]
                if st.method == "c2c":
                    d, _ = accel.nearest_distances(r, q, max(spacing * 2.0, st.max_distance / 50.0),
                                                   st.max_distance)
                    stats.add(d, total)
                    writer.add(q, {"distance": d.astype(np.float32)})
                    continue
                cores = _voxel_first(r[(r[:, 0] >= x0) & (r[:, 0] < x0 + side)
                                       & (r[:, 1] >= y0) & (r[:, 1] < y0 + side)], core)
                if not len(cores):
                    continue
                # the compared points around this tile (cylinders reach into the neighbours)
                qn, _ = cb.get(near)
                qn = qn + (cmp_.shift - origin)
                qn = qn[(qn[:, 0] >= x0 - halo) & (qn[:, 0] <= x0 + side + halo)
                        & (qn[:, 1] >= y0 - halo) & (qn[:, 1] <= y0 + side + halo)]
                normal, _ = accel.normals_at(r, cores, nrad)
                n1, m1, s1 = accel.cylinder_stats(r, cores, normal, cyl, half)
                n2, m2, s2 = accel.cylinder_stats(qn, cores, normal, cyl, half)
                d = m2 - m1
                with np.errstate(invalid="ignore", divide="ignore"):
                    lod = 1.96 * np.sqrt(s1 ** 2 / np.maximum(n1, 1) + s2 ** 2 / np.maximum(n2, 1)) \
                        + st.registration_error
                ok = (n1 >= 2) & (n2 >= 2)
                d = np.where(ok, d, np.nan)
                lod = np.where(ok, lod, np.nan)
                sig = (np.abs(d) > lod).astype(np.uint8)
                stats.add(d, max(int(ref.source.n * (core / max(spacing, 1e-9)) ** -2), 1))
                writer.add(cores, {"distance": d.astype(np.float32), "lod95": lod.astype(np.float32),
                                   "significant": sig, "n_reference": n1, "n_compared": n2,
                                   "nx": normal[:, 0].astype(np.float32), "ny": normal[:, 1].astype(np.float32),
                                   "nz": normal[:, 2].astype(np.float32)})
        summary = stats.summary()
        limit = max(abs(summary.get("p5", 0.0)), abs(summary.get("p95", 0.0)), 1e-6)
        ply = out / ("c2c.ply" if st.method == "c2c" else "m3c2.ply")
        signif = [0, 0]
        count = _write_ply(ply, writer, origin, cmp_.crs or ref.crs, st.method, limit, signif)
        summary.update({
            "method": st.method, "cloud": str(cmp_.path), "reference": str(ref.path),
            "points_written": count, "reference_spacing_m": spacing, "max_distance_m": st.max_distance,
            "colour_limit_m": limit, "output": str(ply),
        })
        if st.method == "m3c2":
            summary.update({"normal_radius_m": nrad, "cylinder_radius_m": cyl, "core_spacing_m": core,
                            "registration_error_m": st.registration_error,
                            "significant": signif[0], "significant_share": signif[0] / max(signif[1], 1)})
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        return summary
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


_PLY_TYPE = {np.dtype(np.float32): "float", np.dtype(np.float64): "double", np.dtype(np.uint8): "uchar",
             np.dtype(np.int32): "int"}


def _write_ply(path: Path, writer: _Writer, origin, crs, method, limit, signif) -> int:
    """Binary PLY of the results: local coordinates (``offset`` comment), colour ramp, scalar fields."""
    count = 0
    dtypes: dict[str, np.dtype] = {}
    for xyz, cols in writer.iterate():
        count += len(xyz)
        for k, v in cols.items():
            dtypes[k] = v.dtype
    fields = [("x", "<f8"), ("y", "<f8"), ("z", "<f8"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    fields += [(k, dtypes.get(k, np.dtype(np.float32)).newbyteorder("<").str) for k in writer.names]
    head = ["ply", "format binary_little_endian 1.0", "comment offset " + " ".join(repr(float(v)) for v in origin)]
    if crs:
        head.append(f"comment crs {crs}")
    head.append(f"comment distances {method}, colour range +/- {limit:.4f} m")
    head.append(f"element vertex {count}")
    head += ["property double x", "property double y", "property double z",
             "property uchar red", "property uchar green", "property uchar blue"]
    head += [f"property {_PLY_TYPE[dtypes.get(k, np.dtype(np.float32))]} {k}" for k in writer.names]
    head.append("end_header")
    with open(path, "wb") as fh:
        fh.write(("\n".join(head) + "\n").encode())
        for xyz, cols in writer.iterate():
            arr = np.empty(len(xyz), dtype=fields)
            arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
            d = cols["distance"].astype(np.float64)
            rgb = _ramp_unsigned(d, limit) if method == "c2c" else _ramp(d, limit)
            arr["red"], arr["green"], arr["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
            for k in writer.names:
                arr[k] = cols[k]
            if "significant" in cols:
                signif[0] += int(cols["significant"].sum())
                signif[1] += int(np.isfinite(d).sum())
            arr.tofile(fh)
    return count

"""Level-of-detail point clouds for the viewers.

A point cloud is sorted once into an octree on disk, the same scheme as COPC:
the root node holds an even selection of the whole cloud (at most one point
in each of 128 x 128 x 128 cells), each of its eight children an even
selection of the points left in its eighth, and so on. Together the nodes
hold every point exactly once, so

* the view reads only the nodes it needs: coarse ones far away or while
  moving, fine ones up close, within a point budget;
* picking reads every node along the click ray, so it works on the
  full-resolution cloud whatever is drawn.

The octree is built piece by piece inside the memory budget (see
:mod:`topolux.core.memory`): the cloud is split into tiles of an octree level
on disk first, each tile is sorted on its own, and only the coarse points that
the tiles share are sorted together. The result is kept next to the cloud
(``.topolux-view/<name>.lod``) and reused until the cloud changes.
"""

from __future__ import annotations

import heapq
import itertools
import json
import logging
import math
import os
import shutil
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

from topolux import accel
from topolux.core import memory

log = logging.getLogger(__name__)

VERSION = 1
_FRESH = itertools.count()
CELLS = 128  # cells per node axis: a node's point spacing is its width / 128
MAX_DEPTH = 14
LEAF_POINTS = 60_000  # about this many points in a deepest node of a surface
MAX_TILE_LEVEL = 5
BUILD_BYTES_PER_POINT = 160  # coordinates, colours, cells, levels and temporaries of one tile
POINT = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                  ("r", "u1"), ("g", "u1"), ("b", "u1"), ("c", "u1")])  # 16 bytes; xyz from the node centre
NODE = np.dtype([("key", "<i8"), ("level", "u1"), ("x", "<i4"), ("y", "<i4"), ("z", "<i4"),
                 ("start", "<i8"), ("count", "<i8")])


def node_key(level, x, y, z):
    level, x, y, z = (np.asarray(v, np.int64) for v in (level, x, y, z))
    return (level << 42) | (x << 28) | (y << 14) | z


def cache_dir(path) -> Path:
    """Where the octrees of a cloud file are kept: one sub folder per version of the file."""
    path = Path(path)
    return path.parent / ".topolux-view" / f"{path.name}.lod"


def _stamp(path) -> dict:
    st = Path(path).stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _generation(path: Path) -> str:
    s = _stamp(path)
    return f"{s['mtime_ns']}-{s['size']}"


def cached(path, directory=None) -> LodCloud | None:
    """The octree kept for a cloud file when it is still up to date, otherwise None."""
    path = Path(path)
    want = {**_stamp(path), "name": path.name}
    for base in ([Path(directory)] if directory else [cache_dir(path), _temp_dir(path)]):
        meta = base / _generation(path) / "meta.json"
        if not meta.exists():
            continue
        try:
            m = json.loads(meta.read_text())
            if m.get("version") == VERSION and m.get("source") == want:
                return LodCloud(meta.parent)
        except (ValueError, OSError, KeyError):
            continue
    return None


def _temp_dir(path: Path) -> Path:
    import hashlib

    h = hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:12]
    return Path(tempfile.gettempdir()) / "topolux-view" / f"{h}-{path.name}.lod"


def _remove_others(base: Path, keep: str) -> None:
    """Remove the octrees of earlier versions of a file. One still open by a view (Windows keeps open files)
    stays until the next time; its description goes first so it is never taken for a current one."""
    for d in base.iterdir() if base.is_dir() else []:
        if d.name == keep or not d.is_dir():
            continue
        try:
            (d / "meta.json").unlink(missing_ok=True)
        except OSError:
            pass
        shutil.rmtree(d, ignore_errors=True)


def open_or_build(path, offset=None, directory=None, progress=None) -> LodCloud:
    """The octree of a cloud file: the one kept from before when the file has not changed, otherwise a
    new one (written next to the file, or under the temporary folder when that is read-only)."""
    path = Path(path)
    hit = cached(path, directory)
    if hit is not None:
        return hit
    base = Path(directory) if directory else cache_dir(path)
    try:
        base.mkdir(parents=True, exist_ok=True)
        probe = base / ".write"
        probe.write_bytes(b"")
        probe.unlink()
    except OSError:
        if directory is not None:
            raise
        base = _temp_dir(path)
        base.mkdir(parents=True, exist_ok=True)
    gen = _generation(path)
    _remove_others(base, gen)
    return build(path, base / gen, offset=offset, progress=progress)


def build(path, out, offset=None, progress=None, leaf_points: int = LEAF_POINTS) -> LodCloud:
    """Sort a cloud file (PLY, LAS, LAZ) into an octree in the folder ``out``.

    ``offset`` is added to the file's coordinates (local PLY files); without it
    the PLY's own offset comment or a ``frame.json`` beside it is used.
    ``progress(fraction)`` is called as the work goes on.
    """
    from topolux.io.cloudsource import PointSource

    path = Path(path)
    src = PointSource.open(path)
    off = np.zeros(3) if offset is None else np.asarray(offset, np.float64)
    if offset is None:
        off = _file_offset(path)
    return build_from_source(src, out, offset=off, progress=progress, leaf_points=leaf_points,
                             source={**_stamp(path), "name": path.name})


def _file_offset(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".ply":
        try:
            from topolux.measure.compare import open_cloud

            shift = np.asarray(open_cloud(path).shift, np.float64)
            if shift.any():
                return shift
        except Exception:  # noqa: BLE001 - no readable header: try frame.json
            pass
        fr = path.parent / "frame.json"
        if fr.exists():
            try:
                o = json.loads(fr.read_text()).get("offset")
                if o is not None:
                    return np.asarray(o, np.float64)
            except ValueError:
                pass
    return np.zeros(3)


def build_from_source(src, out, offset=(0.0, 0.0, 0.0), progress=None, leaf_points: int = LEAF_POINTS,
                      source: dict | None = None) -> LodCloud:
    """Octree of a :class:`topolux.io.cloudsource.PointSource` (coordinates + ``offset``) in ``out``."""
    out = Path(out)
    if out.exists():
        (out / "meta.json").unlink(missing_ok=True)
        shutil.rmtree(out, ignore_errors=True)
        if out.exists():  # files still open elsewhere (Windows): write beside them
            out = out.with_name(f"{out.name}-{os.getpid()}-{next(_FRESH)}")
    out.mkdir(parents=True)
    off = np.asarray(offset, np.float64).reshape(3)
    report = progress or (lambda f: None)
    has_classes = src.classes is not None
    lo, hi = src.bounds()
    n = src.n
    if n == 0 or not np.isfinite(lo).all():
        lo = hi = np.zeros(3)
    center = (lo + hi) / 2
    half = max(float((hi - lo).max()) / 2, 1e-3) * (1 + 1e-9) + 1e-6
    depth = 0
    while depth < MAX_DEPTH and n / 4**depth > leaf_points and (2 * half / CELLS) / 2**depth > 1e-4:
        depth += 1
    grid = CELLS << depth

    def cells_of(xyz):
        return np.floor((xyz - (center - half)) / (2 * half) * grid).clip(0, grid - 1).astype(np.int64)

    # how many points per tile at each candidate tile level: the smallest level whose tiles fit
    cap = memory.count_for(BUILD_BYTES_PER_POINT, 0.3, minimum=200_000)
    tmax = min(depth, MAX_TILE_LEVEL)
    counts = np.zeros(8**tmax, np.int64)
    if n > cap and tmax > 0:
        for _, xyz, _ in src.chunks():
            c = cells_of(xyz[np.isfinite(xyz).all(axis=1)]) >> (depth + 7 - tmax)
            counts += np.bincount((c[:, 0] << (2 * tmax)) | (c[:, 1] << tmax) | c[:, 2], minlength=len(counts))
    tile_level = 0
    if n > cap and tmax > 0:
        idx = np.arange(len(counts))
        ix, iy, iz = idx >> (2 * tmax), (idx >> tmax) & ((1 << tmax) - 1), idx & ((1 << tmax) - 1)
        for tile_level in range(1, tmax + 1):
            sh = tmax - tile_level
            coarse = ((ix >> sh) << (2 * tile_level)) | ((iy >> sh) << tile_level) | (iz >> sh)
            if np.bincount(coarse, counts, minlength=8**tile_level).max() <= cap:
                break
    report(0.1)

    points_path = out / "points.bin"
    nodes: list[np.ndarray] = []
    written = 0

    def write_nodes(level, cells, xyz, rgb, cls):
        """Append the points of nodes at ``level`` (arrays aligned), grouped by node."""
        nonlocal written
        if not len(xyz):
            return
        shift = depth - level.astype(np.int64) + 7
        nx, ny, nz = (cells[:, k] >> shift for k in range(3))
        key = node_key(level, nx, ny, nz)
        order = np.argsort(key, kind="stable")
        key = key[order]
        starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        counts_ = np.diff(np.r_[starts, len(key)])
        lev = level[order][starts].astype(np.int64)
        gx, gy, gz = nx[order][starts], ny[order][starts], nz[order][starts]
        width = 2 * half / (1 << lev)
        cen = np.stack([center[0] - half + (gx + 0.5) * width, center[1] - half + (gy + 0.5) * width,
                        center[2] - half + (gz + 0.5) * width], axis=1)
        rec = np.empty(len(key), POINT)
        rel = xyz[order] - np.repeat(cen, counts_, axis=0)
        rec["x"], rec["y"], rec["z"] = rel[:, 0], rel[:, 1], rel[:, 2]
        if rgb is not None:
            c = rgb[order]
            rec["r"], rec["g"], rec["b"] = c[:, 0], c[:, 1], c[:, 2]
        else:
            rec["r"] = rec["g"] = rec["b"] = 0
        rec["c"] = cls[order] if cls is not None else 0
        with open(points_path, "ab") as fh:
            fh.write(rec.tobytes())
        tab = np.empty(len(starts), NODE)
        tab["key"], tab["level"], tab["x"], tab["y"], tab["z"] = key[starts], lev, gx, gy, gz
        tab["start"] = written + starts
        tab["count"] = counts_
        nodes.append(tab)
        written += len(key)

    def finite(xyz, rgb, cls):
        ok = np.isfinite(xyz).all(axis=1)
        if ok.all():
            return xyz, rgb, cls
        return xyz[ok], (None if rgb is None else rgb[ok]), (None if cls is None else cls[ok])

    candidates: list[tuple] = []
    if tile_level == 0:
        xyz, rgb = src.load()
        cls = src.classes(0, n) if has_classes else None
        xyz, rgb, cls = finite(xyz, rgb, cls)
        perm = np.random.default_rng(0).permutation(len(xyz))
        xyz, cls = xyz[perm], (None if cls is None else cls[perm])
        rgb = None if rgb is None else rgb[perm]
        cells = cells_of(xyz)
        level = accel.octree_levels(cells.astype(np.int32), depth)
        write_nodes(level, cells, xyz, rgb, cls)
        report(0.95)
    else:
        from topolux.io.cloudsource import Buckets

        sh = depth + 7 - tile_level

        def tile_key(xyz):
            ok = np.isfinite(xyz).all(axis=1)
            c = cells_of(np.where(ok[:, None], xyz, center)) >> sh
            k = (c[:, 0] << (2 * tile_level)) | (c[:, 1] << tile_level) | c[:, 2]
            return np.where(ok, k, -1)

        ntiles = 8**tile_level
        with Buckets(src, tile_key, ntiles, workdir=out, with_rgb=True, with_classes=has_classes) as b:
            local_depth = depth - tile_level
            for t in range(ntiles):
                if b.size(t) == 0:
                    continue
                xyz, rgb, cls = b.get([t], with_classes=True)
                perm = np.random.default_rng(t).permutation(len(xyz))
                xyz = xyz[perm]
                rgb = None if rgb is None or not len(rgb) else rgb[perm]
                cls = None if cls is None else cls[perm]
                cells = cells_of(xyz)
                origin = np.array([t >> (2 * tile_level), (t >> tile_level) & ((1 << tile_level) - 1),
                                   t & ((1 << tile_level) - 1)], np.int64) << sh
                local = accel.octree_levels((cells - origin).astype(np.int32), local_depth).astype(np.int64)
                deep = local > 0
                write_nodes(local[deep] + tile_level, cells[deep], xyz[deep],
                            None if rgb is None else rgb[deep], None if cls is None else cls[deep])
                top = ~deep
                candidates.append((cells[top], xyz[top], None if rgb is None else rgb[top],
                                   None if cls is None else cls[top]))
                report(0.1 + 0.8 * (t + 1) / ntiles)
        # the coarse levels above the tiles, from the points each tile put at its top
        cells = np.concatenate([c[0] for c in candidates])
        xyz = np.concatenate([c[1] for c in candidates])
        rgb = np.concatenate([c[2] for c in candidates]) if src.has_rgb and candidates[0][2] is not None else None
        cls = np.concatenate([c[3] for c in candidates]) if has_classes else None
        del candidates
        perm = np.random.default_rng(1).permutation(len(xyz))
        cells, xyz = cells[perm], xyz[perm]
        rgb = None if rgb is None else rgb[perm]
        cls = None if cls is None else cls[perm]
        level = accel.octree_levels((cells >> (depth - tile_level)).astype(np.int32), tile_level).astype(np.int64)
        write_nodes(level, cells, xyz, rgb, cls)
    tab = np.concatenate(nodes) if nodes else np.zeros(0, NODE)
    tab = tab[np.argsort(tab["key"], kind="stable")]
    np.save(out / "nodes.npy", tab)
    if not points_path.exists():
        points_path.write_bytes(b"")
    meta = {"version": VERSION, "center": [float(v) for v in center + off], "half": half, "depth": depth,
            "count": int(written), "has_rgb": bool(src.has_rgb), "has_classes": bool(has_classes),
            "source": source or {}, "tile_level": tile_level}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    report(1.0)
    log.info("view octree: %d points in %d nodes, %d levels", written, len(tab), depth + 1)
    return LodCloud(out)


class LodCloud:
    """An octree written by :func:`build`: node selection for a view, reading nodes, picking."""

    def __init__(self, directory):
        self.dir = Path(directory)
        m = json.loads((self.dir / "meta.json").read_text())
        self.center = np.asarray(m["center"], np.float64)
        self.half = float(m["half"])
        self.depth = int(m["depth"])
        self.count = int(m["count"])
        self.has_rgb = bool(m["has_rgb"])
        self.has_classes = bool(m["has_classes"])
        self.nodes = np.load(self.dir / "nodes.npy")
        size = (self.dir / "points.bin").stat().st_size
        self._points = (np.memmap(self.dir / "points.bin", POINT, mode="r") if size else np.zeros(0, POINT))
        lev = self.nodes["level"].astype(np.int64)
        self.width = 2 * self.half / (1 << lev)  # node widths
        corner = self.center - self.half
        self.centers = np.stack([corner[k] + (self.nodes[a].astype(np.float64) + 0.5) * self.width
                                 for k, a in enumerate("xyz")], axis=1)  # absolute
        keys = self.nodes["key"]
        child = np.full((len(keys), 8), -1, np.int64)
        for k in range(8):
            dx, dy, dz = (k >> 2) & 1, (k >> 1) & 1, k & 1
            ck = node_key(lev + 1, 2 * self.nodes["x"].astype(np.int64) + dx,
                          2 * self.nodes["y"].astype(np.int64) + dy, 2 * self.nodes["z"].astype(np.int64) + dz)
            if not len(keys):
                break
            i = np.minimum(np.searchsorted(keys, ck), len(keys) - 1)
            hit = keys[i] == ck
            child[hit, k] = i[hit]
        self.children = child
        self.roots = np.flatnonzero(lev == 0)
        self._cache: OrderedDict[int, tuple] = OrderedDict()
        self._cached = 0
        self.cache_points = memory.count_for(40, 0.1, minimum=500_000)

    def __len__(self) -> int:
        return self.count

    def close(self) -> None:
        """Let go of the points file, so the octree can be removed."""
        self._cache.clear()
        self._cached = 0
        mm = getattr(self._points, "_mmap", None)
        self._points = np.zeros(0, POINT)
        self.nodes = self.nodes[:0]
        if mm is not None:
            try:
                mm.close()
            except (BufferError, ValueError):
                pass

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if not len(self.nodes):
            return self.center, self.center
        lo = (self.centers - self.width[:, None] / 2).min(axis=0)
        hi = (self.centers + self.width[:, None] / 2).max(axis=0)
        return lo, hi

    def spacing(self, node: int) -> float:
        return float(self.width[node]) / CELLS

    # -- reading -------------------------------------------------------------------------
    def read(self, node: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Points of a node: xyz (float32, from the octree centre ``self.center``), rgb (uint8) and class."""
        hit = self._cache.get(node)
        if hit is not None:
            self._cache.move_to_end(node)
            return hit
        a, c = int(self.nodes["start"][node]), int(self.nodes["count"][node])
        rec = np.asarray(self._points[a:a + c])
        off = (self.centers[node] - self.center).astype(np.float32)
        xyz = np.stack([rec["x"], rec["y"], rec["z"]], axis=1) + off
        rgb = np.stack([rec["r"], rec["g"], rec["b"]], axis=1)
        out = (xyz, rgb, rec["c"].copy())
        self._cache[node] = out
        self._cached += c
        while self._cached > self.cache_points and len(self._cache) > 1:
            _, (x, _, _) = self._cache.popitem(last=False)
            self._cached -= len(x)
        return out

    def read_absolute(self, node: int) -> np.ndarray:
        """Points of a node in double precision, absolute coordinates."""
        a, c = int(self.nodes["start"][node]), int(self.nodes["count"][node])
        rec = np.asarray(self._points[a:a + c])
        return np.stack([rec["x"], rec["y"], rec["z"]], axis=1).astype(np.float64) + self.centers[node]

    def gather(self, nodes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The points of several nodes together (relative to ``self.center``)."""
        parts = [self.read(int(k)) for k in nodes]
        if not parts:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), np.zeros(0, np.uint8)
        return (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
                np.concatenate([p[2] for p in parts]))

    # -- choosing what to draw ---------------------------------------------------------------
    def select(self, eye, rotation, focal: float, width: int, height: int, budget: int,
               min_spacing_px: float = 1.5) -> list[int]:
        """Nodes to draw for a camera at ``eye`` (absolute) with ``rotation`` (rows: right, down or up, forward),
        ``focal`` in pixels: the nodes in view that look largest on screen first, until ``budget`` points;
        a node's children are visited only while its point spacing on screen is above ``min_spacing_px``."""
        if not len(self.nodes):
            return []
        R = np.asarray(rotation, np.float64)
        eye = np.asarray(eye, np.float64)
        tx, ty = (width / 2) / focal, (height / 2) / focal
        sx, sy = math.sqrt(1 + tx * tx), math.sqrt(1 + ty * ty)
        counts = self.nodes["count"]

        def visible_size(k):
            c = R @ (self.centers[k] - eye)
            r = self.width[k] * 0.8660254  # half the cube diagonal
            if c[2] + r <= 0:
                return None
            if abs(c[0]) - r * sx > c[2] * tx or abs(c[1]) - r * sy > c[2] * ty:
                return None
            dist = max(float(np.linalg.norm(c)) - r, 1e-6)
            return self.width[k] * focal / dist

        heap = []
        for k in self.roots:
            s = visible_size(k)
            if s is not None:
                heap.append((-s, int(k)))
        heapq.heapify(heap)
        chosen, total = [], 0
        while heap:
            neg, k = heapq.heappop(heap)
            c = int(counts[k])
            if chosen and total + c > budget:
                break
            chosen.append(k)
            total += c
            if -neg / CELLS <= min_spacing_px:
                continue
            for ch in self.children[k]:
                if ch >= 0:
                    s = visible_size(ch)
                    if s is not None:
                        heapq.heappush(heap, (-s, int(ch)))
        return chosen

    # -- picking on every point ----------------------------------------------------------------
    def pick(self, origin, direction, tolerance: float, max_distance: float = np.inf):
        """The point nearest the ray from ``origin`` (absolute) along ``direction`` within the cone of
        half-angle ``tolerance`` (radians), among every point of the cloud: the first point the ray meets,
        then the one nearest the ray within a short depth after it. None when the ray meets nothing."""
        if not len(self.nodes):
            return None
        o = np.asarray(origin, np.float64)
        d = np.asarray(direction, np.float64)
        d = d / np.linalg.norm(d)
        rel = self.centers - o
        tc = rel @ d
        perp = np.linalg.norm(rel - tc[:, None] * d, axis=1)
        r = self.width * 0.8660254
        far = np.maximum(tc + r, 0)
        cand = np.flatnonzero((tc + r > 0) & (perp <= r + far * tolerance) & (tc - r <= max_distance))
        if not len(cand):
            return None
        entry = np.maximum(tc[cand] - r[cand], 0)
        order = cand[np.argsort(entry)]
        entry = np.sort(entry)
        finest = 2 * self.half / (1 << self.depth) / CELLS
        best_t, found = np.inf, []
        for k, e in zip(order, entry):
            if e > best_t + max(0.01 * best_t, 4 * finest):
                break
            P = self.read_absolute(int(k))
            if not len(P):
                continue
            v = P - o
            t = v @ d
            q = np.linalg.norm(v - t[:, None] * d, axis=1)
            ok = (t > 0) & (q <= t * tolerance) & (t <= max_distance)
            if ok.any():
                found.append((P[ok], t[ok], q[ok]))
                best_t = min(best_t, float(t[ok].min()))
        if not found:
            return None
        P = np.concatenate([f[0] for f in found])
        t = np.concatenate([f[1] for f in found])
        q = np.concatenate([f[2] for f in found])
        near = t <= best_t + max(0.01 * best_t, 4 * finest)
        i = np.flatnonzero(near)[np.argmin(q[near] / t[near])]
        return P[i]


def clear_cache(path) -> None:
    """Remove the kept octrees of a cloud file (one still open by a view goes once it is closed)."""
    d = cache_dir(path)
    if d.exists():
        _remove_others(d, "")
        shutil.rmtree(d, ignore_errors=True)
    parent = d.parent
    if parent.exists() and not os.listdir(parent):
        parent.rmdir()

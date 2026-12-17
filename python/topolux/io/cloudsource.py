"""Point clouds read piece by piece, sized from the memory budget.

A dense cloud can hold more points than fit in memory. Steps that go over
every point (gridding, ground filtering, writing LAS) read it through a
:class:`PointSource` in chunks; steps that need the points of one area at a
time sort them into :class:`Buckets` first (an external sort: each chunk is
sorted by its bucket key and kept on disk, so one bucket is read back from
every chunk's run without the rest).

When the whole cloud fits in the budget a source reads it in one chunk and
the buckets stay in memory, so small projects take the plain path.
"""

from __future__ import annotations

import logging
import os
import shutil
import struct
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from topolux.core import memory

log = logging.getLogger(__name__)

# working bytes per point while a chunk is processed: xyz float64 (24), rgb (3),
# keys and indices (16) and the temporaries of the step that uses it
WORK_BYTES_PER_POINT = 96
SAMPLE_POINTS = 2_000_000


class PointSource:
    """A cloud of ``n`` points read in index ranges: ``read(start, stop) -> (xyz float64, rgb uint8 or None)``."""

    def __init__(self, n: int, reader: Callable[[int, int], tuple[np.ndarray, np.ndarray | None]],
                 has_rgb: bool, path: Path | None = None):
        self.n = int(n)
        self._reader = reader
        self.has_rgb = has_rgb
        self.path = path
        self.classes: Callable[[int, int], np.ndarray] | None = None  # ASPRS codes, for LAS files

    def __len__(self) -> int:
        return self.n

    # -- opening -----------------------------------------------------------
    @classmethod
    def from_arrays(cls, xyz: np.ndarray, rgb: np.ndarray | None = None) -> PointSource:
        xyz = np.asarray(xyz)

        def read(a, b):
            return np.asarray(xyz[a:b], np.float64), (None if rgb is None else np.asarray(rgb[a:b], np.uint8))

        return cls(len(xyz), read, rgb is not None)

    @classmethod
    def open(cls, path) -> PointSource:
        """A PLY (binary or ASCII), LAS or LAZ file; binary PLY and LAS files are memory-mapped, LAZ
        files decompressed piece by piece, none loaded at once."""
        path = Path(path)
        with open(path, "rb") as fh:
            magic = fh.read(4)
        if magic == b"LASF":
            return cls._open_las(path)
        if magic[:3] == b"ply":
            return cls._open_ply(path)
        raise ValueError(f"{path}: not a PLY, LAS or LAZ file")

    @classmethod
    def _open_ply(cls, path: Path) -> PointSource:
        from topolux.io.pointcloud import _PLY_TYPES, read_ply

        fmt, props, n, in_vertex = None, [], 0, False
        with open(path, "rb") as fh:
            fh.readline()
            while True:
                line = fh.readline()
                if not line:
                    raise ValueError(f"{path}: truncated header")
                p = line.decode("ascii", errors="ignore").split()
                if not p:
                    continue
                if p[0] == "end_header":
                    break
                if p[0] == "format":
                    fmt = p[1]
                elif p[0] == "element":
                    in_vertex = p[1] == "vertex"
                    if in_vertex:
                        n = int(p[2])
                elif p[0] == "property" and in_vertex and p[1] != "list":
                    props.append((p[2], _PLY_TYPES[p[1]]))
            offset = fh.tell()
        names = [k for k, _ in props]
        has_rgb = all(c in names for c in ("red", "green", "blue"))
        if fmt == "ascii":  # small by nature: read once
            xyz, rgb, _ = read_ply(path)
            src = cls.from_arrays(xyz, rgb)
            src.path = path
            return src
        endian = "<" if fmt == "binary_little_endian" else ">"
        data = np.memmap(path, dtype=np.dtype([(k, endian + t) for k, t in props]), mode="r",
                         offset=offset, shape=(n,))

        def read(a, b):
            d = data[a:b]
            xyz = np.stack([np.asarray(d[k], np.float64) for k in ("x", "y", "z")], axis=1)
            rgb = np.stack([np.asarray(d[c]) for c in ("red", "green", "blue")], axis=1).astype(np.uint8) \
                if has_rgb else None
            return xyz, rgb

        return cls(n, read, has_rgb, path)

    @classmethod
    def _open_las(cls, path: Path) -> PointSource:
        h = las_header(path)
        if h["compressed"]:
            return cls._open_laz(path, h)
        dt = las_dtype(h["format"], h["record_length"])
        data = np.memmap(path, dtype=dt, mode="r", offset=h["start"], shape=(h["count"],))
        scale, off, has_rgb = h["scale"], h["offset"], "red" in dt.names

        def read(a, b):
            return _las_points(data[a:b], scale, off, has_rgb)

        src = cls(h["count"], read, has_rgb, path)
        src.classes = lambda a, b: np.array(data[a:b]["classification"])
        return src

    @classmethod
    def _open_laz(cls, path: Path, h: dict) -> PointSource:
        """LAZ, decompressed piece by piece in file order (fast for reading in order, as the steps do)."""
        from topolux.io.laz import _lazrs

        lazrs = _lazrs()
        dt = las_dtype(h["format"], h["record_length"])
        scale, off, has_rgb = h["scale"], h["offset"], "red" in dt.names
        state = {"fh": None, "dec": None, "pos": 0}

        def restart():
            if state["fh"] is not None:
                state["fh"].close()
            fh = open(path, "rb")
            fh.seek(h["start"])
            state.update(fh=fh, dec=lazrs.LasZipDecompressor(fh, h["laszip"]), pos=0)

        def take(k):
            buf = bytearray(k * h["record_length"])
            view, step = memoryview(buf), 500_000 * h["record_length"]
            for i in range(0, len(buf), step):
                state["dec"].decompress_many(view[i:i + step])
            state["pos"] += k
            return np.frombuffer(bytes(buf), dt, count=k)

        def records(a, b):
            if state["dec"] is None or a < state["pos"]:
                restart()
            while state["pos"] < a:  # skip to ``a`` in pieces
                take(min(a - state["pos"], 1_000_000))
            return take(b - a)

        def read(a, b):
            return _las_points(records(a, b), scale, off, has_rgb)

        src = cls(h["count"], read, has_rgb, path)
        src.classes = lambda a, b: np.array(records(a, b)["classification"])
        return src

    # -- reading -----------------------------------------------------------
    def read(self, start: int = 0, stop: int | None = None):
        stop = self.n if stop is None else min(int(stop), self.n)
        return self._reader(int(start), stop)

    def chunk_size(self, share: float = 0.25, bytes_per_point: float = WORK_BYTES_PER_POINT) -> int:
        return memory.count_for(bytes_per_point, share, minimum=10_000)

    def fits(self, bytes_per_point: float = WORK_BYTES_PER_POINT, share: float = 0.5) -> bool:
        """Whether every point at once fits ``share`` of the active budget."""
        return memory.fits(self.n * bytes_per_point, share)

    def chunks(self, size: int | None = None, share: float = 0.25,
               bytes_per_point: float = WORK_BYTES_PER_POINT) -> Iterator[tuple[int, np.ndarray, np.ndarray | None]]:
        """``(start, xyz, rgb)`` for consecutive pieces of the cloud."""
        size = max(1, int(size or self.chunk_size(share, bytes_per_point)))
        for a in range(0, self.n, size):
            xyz, rgb = self.read(a, a + size)
            yield a, xyz, rgb

    def load(self):
        """Every point at once (only for steps that need them together)."""
        return self.read(0, self.n)

    def sample(self, k: int = SAMPLE_POINTS, with_rgb: bool = False):
        """About ``k`` points spread evenly through the file (for bounds, densities and thinning).

        Returns ``xyz``, or ``(xyz, rgb)`` with ``with_rgb``.
        """
        if self.n <= k:
            xyz, rgb = self.read()
            return (xyz, rgb) if with_rgb else xyz
        step = self.n / k
        xs, cs, size = [], [], max(1, self.chunk_size())
        idx = np.floor(np.arange(k) * step).astype(np.int64)
        for a in range(0, self.n, size):
            sel = idx[(idx >= a) & (idx < a + size)]
            if len(sel):
                xyz, rgb = self.read(int(sel[0]), int(sel[-1]) + 1)
                xs.append(xyz[sel - sel[0]])
                if with_rgb and rgb is not None:
                    cs.append(rgb[sel - sel[0]])
        xyz = np.concatenate(xs) if xs else np.zeros((0, 3))
        if not with_rgb:
            return xyz
        return xyz, (np.concatenate(cs) if cs else None)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Exact min and max of the finite points."""
        lo = np.full(3, np.inf)
        hi = np.full(3, -np.inf)
        for _, xyz, _ in self.chunks():
            ok = np.isfinite(xyz).all(axis=1)
            if ok.any():
                lo = np.minimum(lo, xyz[ok].min(axis=0))
                hi = np.maximum(hi, xyz[ok].max(axis=0))
        return lo, hi


def las_header(path) -> dict:
    """Header of a LAS or LAZ file (versions 1.0 to 1.4): where the points start, how many, their
    format, scale and offset, and the LASzip record of a compressed file."""
    with open(path, "rb") as fh:
        head = fh.read(375)
        if head[:4] != b"LASF":
            raise ValueError(f"{path}: not a LAS file")
        minor = head[25]
        header_size, start, n_vlr = struct.unpack_from("<HII", head, 94)
        fmt_byte, rec_len, count = struct.unpack_from("<BHI", head, 104)
        scale = np.array(struct.unpack_from("<3d", head, 131))
        off = np.array(struct.unpack_from("<3d", head, 155))
        if minor >= 4 and len(head) >= 255:
            count = struct.unpack_from("<Q", head, 247)[0] or count
        laszip = None
        if fmt_byte & 0x80 or fmt_byte & 0x40:
            fh.seek(header_size)
            for _ in range(n_vlr):
                vh = fh.read(54)
                user, record, length = vh[2:18].rstrip(b"\0"), *struct.unpack_from("<HH", vh, 18)
                body = fh.read(length)
                if user == b"laszip encoded" and record == 22204:
                    laszip = body
            if laszip is None:
                raise ValueError(f"{path}: compressed points without a LASzip record")
    return {"start": start, "count": int(count), "format": fmt_byte & 0x3F, "record_length": rec_len,
            "scale": scale, "offset": off, "compressed": laszip is not None, "laszip": laszip}


# byte where the colour of a point record starts, by point format (formats without colour are absent)
_RGB_AT = {2: 20, 3: 28, 5: 28, 7: 30, 8: 30, 10: 30}


def las_dtype(fmt: int, rec_len: int) -> np.dtype:
    """Coordinates, class and colour of a LAS point record of format ``fmt`` (0 to 10)."""
    if fmt > 10:
        raise ValueError(f"LAS point format {fmt} is not supported")
    names, formats, offsets = ["X", "Y", "Z", "classification"], ["<i4", "<i4", "<i4", "u1"], [0, 4, 8,
                                                                                               16 if fmt >= 6 else 15]
    if fmt in _RGB_AT:
        names += ["red", "green", "blue"]
        formats += ["<u2"] * 3
        offsets += [_RGB_AT[fmt], _RGB_AT[fmt] + 2, _RGB_AT[fmt] + 4]
    return np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": rec_len})


def _las_points(d, scale, off, has_rgb):
    xyz = np.stack([d["X"], d["Y"], d["Z"]], axis=1) * scale + off
    rgb = (np.stack([d["red"], d["green"], d["blue"]], axis=1) // 257).astype(np.uint8) if has_rgb else None
    return xyz, rgb


class Buckets:
    """Points sorted into ``nkeys`` buckets by ``key(xyz) -> int64`` (negative keys are dropped).

    Each chunk of the source becomes one run sorted by key; a run is kept on
    disk under ``workdir`` unless the whole source is one chunk. ``get(keys)``
    returns the points of those buckets from every run.
    """

    def __init__(self, source: PointSource, key: Callable[[np.ndarray], np.ndarray], nkeys: int,
                 workdir=None, with_rgb: bool = False, share: float = 0.25, with_classes: bool = False):
        self.nkeys = int(nkeys)
        self.with_rgb = with_rgb and source.has_rgb
        self.with_classes = with_classes and source.classes is not None
        self._runs: list[tuple[np.ndarray, np.ndarray | None, np.ndarray]] = []
        self._classes: list[np.ndarray | None] = []
        size = source.chunk_size(share)
        self._dir = None
        if source.n > size:
            self._dir = Path(tempfile.mkdtemp(prefix="topolux_buckets_",
                                              dir=workdir or os.environ.get("TOPOLUX_TMP")))
        self.count = 0
        for i, (a, xyz, rgb) in enumerate(source.chunks(size)):
            cls = source.classes(a, a + len(xyz)) if self.with_classes else None
            k = np.asarray(key(xyz), np.int64)
            keep = (k >= 0) & (k < self.nkeys)
            order = np.flatnonzero(keep)
            order = order[np.argsort(k[order], kind="stable")]
            ks = k[order]
            offsets = np.searchsorted(ks, np.arange(self.nkeys + 1)).astype(np.int64)
            pts = xyz[order]
            col = rgb[order] if self.with_rgb and rgb is not None else None
            cl = cls[order] if cls is not None else None
            del xyz, rgb, cls, k, ks, order
            if self._dir is not None:
                pts = _spill(pts, self._dir / f"run{i}_xyz.npy")
                if col is not None:
                    col = _spill(col, self._dir / f"run{i}_rgb.npy")
                if cl is not None:
                    cl = _spill(cl, self._dir / f"run{i}_cls.npy")
            self._runs.append((pts, col, offsets))
            self._classes.append(cl)
            self.count += len(pts)

    def size(self, key: int) -> int:
        return int(sum(o[key + 1] - o[key] for _, _, o in self._runs))

    def get(self, keys, with_classes: bool = False):
        """``(xyz, rgb or None)`` of the buckets ``keys``; with ``with_classes`` also their classes (or None)."""
        xs, cs, ls = [], [], []
        for (pts, col, o), cl in zip(self._runs, self._classes):
            for k in keys:
                a, b = o[k], o[k + 1]
                if b > a:
                    xs.append(np.asarray(pts[a:b]))
                    if col is not None:
                        cs.append(np.asarray(col[a:b]))
                    if cl is not None:
                        ls.append(np.asarray(cl[a:b]))
        xyz = np.concatenate(xs) if xs else np.zeros((0, 3))
        rgb = (np.concatenate(cs) if cs else np.zeros((0, 3), np.uint8)) if self.with_rgb else None
        if not with_classes:
            return xyz, rgb
        classes = (np.concatenate(ls) if ls else np.zeros(0, np.uint8)) if self.with_classes else None
        return xyz, rgb, classes

    def close(self) -> None:
        self._runs = []
        self._classes = []
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()


def _spill(arr: np.ndarray, path: Path) -> np.ndarray:
    np.save(path, arr)
    return np.load(path, mmap_mode="r")


def load_thinned(source: PointSource, bytes_per_point: float, what: str, share: float = 0.5,
                 max_points: int | None = None):
    """Every point, or an even selection of them when all would not fit ``share`` of the budget
    (or exceed ``max_points``). Returns ``(xyz, rgb)``; a step that needs every point at once
    (surface reconstruction, Gaussian splats) takes the densest cloud the budget allows.
    """
    k = memory.count_for(bytes_per_point, share, minimum=10_000)
    if max_points and int(max_points) <= k:
        k = int(max_points)
        if source.n > k:  # the step's own setting, not the memory, sets the count
            log.info("%s: using %d of %d points (%.0f %%), the setting's limit", what, k, source.n,
                     100.0 * k / source.n)
            return source.sample(k, with_rgb=True)
    if source.n <= k:
        return source.load()
    log.warning("%s: using %d of %d points (%.0f %%) to stay within the memory budget of %.1f GB",
                what, k, source.n, 100.0 * k / source.n, memory.active() / memory.GB)
    return source.sample(k, with_rgb=True)


def read_region(source: PointSource, bounds=None, pad: float = 0.0, offset=(0.0, 0.0, 0.0),
                bytes_per_point: float = WORK_BYTES_PER_POINT, what: str = "Reading points"):
    """``(xyz, classes or None)`` of the points inside ``bounds`` (xmin, ymin, xmax, ymax, in the
    coordinates of ``xyz + offset``), read piece by piece; without bounds every point, or an even
    selection when they do not fit half of the memory budget."""
    off = np.asarray(offset, np.float64)
    if bounds is None:
        if source.fits(bytes_per_point):
            xyz, _ = source.load()
            return xyz + off, (source.classes(0, source.n) if source.classes else None)
        k = memory.count_for(bytes_per_point, 0.5, minimum=10_000)
        log.warning("%s: using %d of %d points to stay within the memory budget", what, k, source.n)
        idx = np.floor(np.arange(k) * (source.n / k)).astype(np.int64)
        xs, cs = [], []
        for a, xyz, _ in source.chunks():
            sel = idx[(idx >= a) & (idx < a + len(xyz))] - a
            xs.append(xyz[sel] + off)
            if source.classes:
                cs.append(source.classes(a, a + len(xyz))[sel])
        return np.concatenate(xs), (np.concatenate(cs) if cs else None)
    x0, y0, x1, y1 = (float(v) for v in bounds)
    xs, cs = [], []
    for a, xyz, _ in source.chunks():
        xyz = xyz + off
        sel = (xyz[:, 0] >= x0 - pad) & (xyz[:, 0] <= x1 + pad) & (xyz[:, 1] >= y0 - pad) & (xyz[:, 1] <= y1 + pad)
        xs.append(xyz[sel])
        if source.classes:
            cs.append(source.classes(a, a + len(sel))[sel])
    xyz = np.concatenate(xs) if xs else np.zeros((0, 3))
    return xyz, (np.concatenate(cs) if source.classes else None)

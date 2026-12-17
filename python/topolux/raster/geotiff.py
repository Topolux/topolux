"""Tiled, deflate-compressed GeoTIFF writer and reader.

Written in plain Python so that DSM and orthomosaic output needs no GDAL.
Tiles are compressed in parallel threads (zlib releases the GIL). When the
GDAL Python bindings are installed, :func:`write_geotiff` can convert the
result to a Cloud Optimized GeoTIFF with overviews.
"""

from __future__ import annotations

import logging
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from topolux.core.files import replace_file
from topolux.georef.crs import epsg_code

log = logging.getLogger(__name__)

TILE = 256
_TYPES = {1: ("B", 1), 2: ("s", 1), 3: ("H", 2), 4: ("I", 4), 12: ("d", 8), 16: ("Q", 8)}
_SAMPLE_FORMAT = {"u": 1, "i": 2, "f": 3}


@dataclass
class GeoInfo:
    x_left: float
    y_top: float
    res: float
    crs: str | None = None
    nodata: float | None = None


def _tag(code, typ, values):
    if isinstance(values, (bytes, str)):
        values = values.encode() if isinstance(values, str) else values
        values = values + b"\0"
        return (code, 2, len(values), values)
    values = list(values) if hasattr(values, "__len__") else [values]
    return (code, typ, len(values), values)


class GeoTiffWriter:
    """Streaming tiled GeoTIFF writer.

    Blocks are written as they are produced (any order, aligned to the
    256-pixel TIFF tile), so a raster larger than memory can be written tile
    by tile. Tiles never written are filled with ``nodata`` (or zero).

    >>> with GeoTiffWriter(path, rows, cols, 1, np.float32, geo) as w:
    ...     w.write(r0, c0, block)
    """

    def __init__(self, path, rows: int, cols: int, bands: int, dtype, geo: GeoInfo, compress: bool = True,
                 threads: int = 4, cog: bool = True):
        self.path = Path(path)
        self.rows, self.cols, self.bands = int(rows), int(cols), int(bands)
        self.dtype = np.dtype(dtype).newbyteorder("<")
        self.geo, self.compress, self.cog = geo, compress, cog
        self.across = (self.cols + TILE - 1) // TILE
        self.down = (self.rows + TILE - 1) // TILE
        self.offsets = [0] * (self.across * self.down)
        self.counts = [0] * (self.across * self.down)
        self._pool = ThreadPoolExecutor(max_workers=threads) if threads > 1 else None
        self._tmp = self.path.with_suffix(self.path.suffix + ".part")
        self._fh = open(self._tmp, "wb")
        self._fh.write(struct.pack("<2sHI", b"II", 42, 0))  # IFD offset patched on close
        self._pos = 8

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        if exc_type is None:
            self.close()
        else:
            self.abort()

    def _fill_value(self):
        if self.geo.nodata is not None and self.dtype.kind == "f":
            return self.geo.nodata
        return 0

    def _encode(self, block: np.ndarray) -> bytes:
        if block.shape[0] != TILE or block.shape[1] != TILE:
            pad = np.full((TILE, TILE, self.bands), self._fill_value(), dtype=self.dtype)
            pad[: block.shape[0], : block.shape[1]] = block
            block = pad
        raw = np.ascontiguousarray(block, dtype=self.dtype).tobytes()
        return zlib.compress(raw, 6) if self.compress else raw

    def _append(self, k: int, blob: bytes) -> None:
        self.offsets[k] = self._pos
        self.counts[k] = len(blob)
        self._fh.write(blob)
        self._pos += len(blob)

    def write(self, r0: int, c0: int, block: np.ndarray) -> None:
        """Write ``block`` (rows, cols[, bands]) with its top-left pixel at (r0, c0).

        ``r0`` and ``c0`` must be multiples of 256; the block is cut at the
        raster edge and should otherwise span whole tiles.
        """
        if r0 % TILE or c0 % TILE:
            raise ValueError("blocks must start on a 256-pixel tile boundary")
        arr = np.asarray(block)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        if arr.shape[2] != self.bands:
            raise ValueError(f"expected {self.bands} bands, got {arr.shape[2]}")
        arr = arr[: self.rows - r0, : self.cols - c0]
        keys, parts = [], []
        for tr in range(0, arr.shape[0], TILE):
            for tc in range(0, arr.shape[1], TILE):
                keys.append(((r0 + tr) // TILE) * self.across + (c0 + tc) // TILE)
                parts.append(arr[tr : tr + TILE, tc : tc + TILE])
        blobs = list(self._pool.map(self._encode, parts)) if self._pool and len(parts) > 1 else \
            [self._encode(b) for b in parts]
        for k, blob in zip(keys, blobs):
            self._append(k, blob)

    def abort(self) -> None:
        if self._pool:
            self._pool.shutdown()
        self._fh.close()
        self._tmp.unlink(missing_ok=True)

    def close(self) -> Path:
        if self._fh.closed:
            return self.path
        if self._pool:
            self._pool.shutdown()
        missing = [k for k, c in enumerate(self.counts) if c == 0]
        if missing:
            blank = self._encode(np.empty((0, 0, self.bands), self.dtype))
            first = self._pos
            self._fh.write(blank)
            self._pos += len(blank)
            for k in missing:
                self.offsets[k], self.counts[k] = first, len(blank)
        if self._pos % 2:
            self._fh.write(b"\0")
            self._pos += 1
        ifd_offset = self._pos
        self._fh.write(self._ifd(ifd_offset))
        self._fh.seek(4)
        self._fh.write(struct.pack("<I", ifd_offset))
        self._fh.close()
        if self.cog and _to_cog(self._tmp, self.path):
            self._tmp.unlink(missing_ok=True)
        else:
            replace_file(self._tmp, self.path)
        return self.path

    def _ifd(self, ifd_offset: int) -> bytes:
        dt, bands, geo = self.dtype, self.bands, self.geo
        rgb = dt == np.uint8 and bands in (3, 4)
        tags = [
            _tag(256, 4, self.cols),
            _tag(257, 4, self.rows),
            _tag(258, 3, [dt.itemsize * 8] * bands),
            _tag(259, 3, 8 if self.compress else 1),
            _tag(262, 3, 2 if rgb else 1),
            _tag(277, 3, bands),
            _tag(284, 3, 1),
            _tag(322, 4, TILE),
            _tag(323, 4, TILE),
            _tag(324, 4, self.offsets),
            _tag(325, 4, self.counts),
        ]
        if self._pos > 0xFFFFFFFF:
            raise ValueError("raster file over 4 GB; use a coarser resolution (BigTIFF is not written yet)")
        if rgb and bands == 4:
            tags.append(_tag(338, 3, 2))  # unassociated alpha
        elif bands > 1 and not rgb:
            tags.append(_tag(338, 3, [0] * (bands - 1)))
        tags.append(_tag(339, 3, [_SAMPLE_FORMAT[dt.kind]] * bands))
        tags.append(_tag(33550, 12, [geo.res, geo.res, 0.0]))
        tags.append(_tag(33922, 12, [0.0, 0.0, 0.0, geo.x_left, geo.y_top, 0.0]))
        epsg = epsg_code(geo.crs)
        keys = [(1025, 0, 1, 1)]  # PixelIsArea
        if epsg:
            geographic = 4000 <= epsg < 5000
            keys.insert(0, (1024, 0, 1, 2 if geographic else 1))
            keys.append((2048 if geographic else 3072, 0, 1, epsg))
        gk = [1, 1, 0, len(keys)] + [v for k in keys for v in k]
        tags.append(_tag(34735, 3, gk))
        if geo.nodata is not None:
            tags.append(_tag(42113, 2, "nan" if np.isnan(geo.nodata) else repr(float(geo.nodata))))
        tags.sort(key=lambda t: t[0])
        ifd_size = 2 + 12 * len(tags) + 4
        overflow_pos = ifd_offset + ifd_size
        entries, overflow = [], bytearray()
        for code, typ, count, values in tags:
            fmt, size = _TYPES[typ]
            payload = values if typ == 2 else struct.pack(f"<{count}{fmt}", *values)
            if len(payload) <= 4:
                entries.append(struct.pack("<HHI", code, typ, count) + payload.ljust(4, b"\0"))
            else:
                off = overflow_pos + len(overflow)
                entries.append(struct.pack("<HHII", code, typ, count, off))
                overflow += payload
                if len(overflow) % 2:
                    overflow += b"\0"
        return struct.pack("<H", len(tags)) + b"".join(entries) + struct.pack("<I", 0) + bytes(overflow)


def write_geotiff(path, data: np.ndarray, geo: GeoInfo, compress: bool = True, threads: int = 4,
                  cog: bool = True, block_rows: int = 2048) -> Path:
    """Write a 2D (rows, cols) or 3D (rows, cols, bands) array (memory-mapped arrays work too).

    uint8 arrays with 3 or 4 bands are written as RGB / RGBA.
    """
    arr = data if data.ndim == 3 else data[:, :, None]
    rows, cols, bands = arr.shape
    step = max(TILE, block_rows // TILE * TILE)
    with GeoTiffWriter(path, rows, cols, bands, arr.dtype, geo, compress, threads, cog) as w:
        for r0 in range(0, rows, step):
            w.write(r0, 0, arr[r0 : r0 + step])
    return Path(path)


def _to_cog(src: Path, dst: Path) -> bool:
    try:  # pragma: no cover - only with GDAL installed
        from osgeo import gdal
    except ImportError:
        return False
    try:  # pragma: no cover
        gdal.UseExceptions()
        gdal.Translate(str(dst), str(src), format="COG", creationOptions=["COMPRESS=DEFLATE", "NUM_THREADS=ALL_CPUS"])
        return True
    except Exception as exc:  # pragma: no cover
        log.warning("COG conversion failed (%s); keeping the tiled GeoTIFF", exc)
        return False


class GeoTiffReader:
    """Window reads of a tiled or striped GeoTIFF; only the tiles a window needs are decoded."""

    def __init__(self, path):
        self.path = Path(path)
        with open(self.path, "rb") as fh:
            head = fh.read(8)
            if head[:2] != b"II":
                raise ValueError("only little-endian TIFF is supported")
            (ifd,) = struct.unpack_from("<I", head, 4)
            fh.seek(ifd)
            (n,) = struct.unpack("<H", fh.read(2))
            entries = fh.read(12 * n)
            tags = {}
            for k in range(n):
                code, typ, count = struct.unpack_from("<HHI", entries, 12 * k)
                fmt, size = _TYPES.get(typ, ("B", 1))
                total = size * count
                if total <= 4:
                    payload = entries[12 * k + 8:12 * k + 8 + total]
                else:
                    (off,) = struct.unpack_from("<I", entries, 12 * k + 8)
                    fh.seek(off)
                    payload = fh.read(total)
                if typ == 2:
                    tags[code] = payload[:count].rstrip(b"\0").decode()
                else:
                    tags[code] = list(struct.unpack(f"<{count}{fmt}", payload))
        self.tags = tags
        self.cols, self.rows = tags[256][0], tags[257][0]
        self.bands = tags.get(277, [1])[0]
        kind = {1: "u", 2: "i", 3: "f"}[tags.get(339, [1])[0]]
        self.dtype = np.dtype(f"<{kind}{tags[258][0] // 8}")
        self.compressed = tags.get(259, [1])[0] == 8
        if 322 in tags:
            self.tw, self.th = tags[322][0], tags[323][0]
            self.offsets, self.counts = tags[324], tags[325]
        else:
            self.tw, self.th = self.cols, tags.get(278, [self.rows])[0]
            self.offsets, self.counts = tags[273], tags[279]
        scale = tags.get(33550, [1.0, 1.0, 0.0])
        tie = tags.get(33922, [0, 0, 0, 0.0, 0.0, 0.0])
        crs = None
        gk = tags.get(34735)
        if gk:
            for i in range(4, len(gk), 4):
                if gk[i] in (3072, 2048):
                    crs = f"EPSG:{gk[i + 3]}"
        nod = tags.get(42113)
        self.geo = GeoInfo(tie[3], tie[4], scale[0], crs, float(nod) if nod is not None else None)

    def read(self, r0: int = 0, c0: int = 0, rows: int | None = None, cols: int | None = None) -> np.ndarray:
        """Window (rows, cols, bands); cells outside the raster get nodata (or 0)."""
        rows = self.rows - r0 if rows is None else rows
        cols = self.cols - c0 if cols is None else cols
        fill = self.geo.nodata if self.geo.nodata is not None and self.dtype.kind == "f" else 0
        out = np.full((rows, cols, self.bands), fill, self.dtype)
        across = (self.cols + self.tw - 1) // self.tw
        tr0, tr1 = max(r0, 0) // self.th, (min(r0 + rows, self.rows) - 1) // self.th
        tc0, tc1 = max(c0, 0) // self.tw, (min(c0 + cols, self.cols) - 1) // self.tw
        if tr1 < tr0 or tc1 < tc0:
            return out
        with open(self.path, "rb") as fh:
            for tr in range(tr0, tr1 + 1):
                for tc in range(tc0, tc1 + 1):
                    k = tr * across + tc
                    if k >= len(self.offsets) or self.counts[k] == 0:
                        continue
                    fh.seek(self.offsets[k])
                    b = fh.read(self.counts[k])
                    blk = np.frombuffer(zlib.decompress(b) if self.compressed else b, self.dtype)
                    blk = blk.reshape(-1, self.tw, self.bands)
                    br0, bc0 = tr * self.th, tc * self.tw
                    a0, a1 = max(br0, r0), min(br0 + len(blk), r0 + rows, self.rows)
                    b0, b1 = max(bc0, c0), min(bc0 + self.tw, c0 + cols, self.cols)
                    if a1 > a0 and b1 > b0:
                        out[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = blk[a0 - br0:a1 - br0, b0 - bc0:b1 - bc0]
        return out


def read_geotiff(path):
    """Read a tiled or striped, uncompressed or deflate GeoTIFF (single image).

    Returns (array (rows, cols) or (rows, cols, bands), GeoInfo).
    """
    raw = Path(path).read_bytes()
    if raw[:2] != b"II":
        raise ValueError("only little-endian TIFF is supported")
    (ifd,) = struct.unpack_from("<I", raw, 4)
    (n,) = struct.unpack_from("<H", raw, ifd)
    tags = {}
    for k in range(n):
        code, typ, count = struct.unpack_from("<HHI", raw, ifd + 2 + 12 * k)
        fmt, size = _TYPES.get(typ, ("B", 1))
        total = size * count
        off = ifd + 2 + 12 * k + 8 if total <= 4 else struct.unpack_from("<I", raw, ifd + 2 + 12 * k + 8)[0]
        if typ == 2:
            tags[code] = raw[off : off + count].rstrip(b"\0").decode()
        else:
            tags[code] = list(struct.unpack_from(f"<{count}{fmt}", raw, off))
    cols, rows = tags[256][0], tags[257][0]
    bands = tags.get(277, [1])[0]
    bits = tags[258][0]
    kind = {1: "u", 2: "i", 3: "f"}[tags.get(339, [1])[0]]
    dt = np.dtype(f"<{kind}{bits // 8}")
    comp = tags.get(259, [1])[0]
    out = np.zeros((rows, cols, bands), dtype=dt)

    def dec(b):
        return zlib.decompress(b) if comp == 8 else b

    if 322 in tags:
        tw, th = tags[322][0], tags[323][0]
        across = (cols + tw - 1) // tw
        for k, (o, c) in enumerate(zip(tags[324], tags[325])):
            if c == 0:
                continue
            tr, tc = divmod(k, across)
            blk = np.frombuffer(dec(raw[o : o + c]), dtype=dt).reshape(th, tw, bands)
            r0, c0 = tr * th, tc * tw
            r1, c1 = min(r0 + th, rows), min(c0 + tw, cols)
            out[r0:r1, c0:c1] = blk[: r1 - r0, : c1 - c0]
    else:
        rps = tags.get(278, [rows])[0]
        for k, (o, c) in enumerate(zip(tags[273], tags[279])):
            r0 = k * rps
            blk = np.frombuffer(dec(raw[o : o + c]), dtype=dt).reshape(-1, cols, bands)
            out[r0 : r0 + len(blk)] = blk
    scale = tags.get(33550, [1.0, 1.0, 0.0])
    tie = tags.get(33922, [0, 0, 0, 0.0, 0.0, 0.0])
    crs = None
    gk = tags.get(34735)
    if gk:
        for i in range(4, len(gk), 4):
            if gk[i] in (3072, 2048):
                crs = f"EPSG:{gk[i + 3]}"
    nod = tags.get(42113)
    nodata = float(nod) if nod is not None else None
    arr = out[:, :, 0] if bands == 1 else out
    return arr, GeoInfo(tie[3], tie[4], scale[0], crs, nodata)

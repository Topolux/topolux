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


def write_geotiff(path, data: np.ndarray, geo: GeoInfo, compress: bool = True, threads: int = 4,
                  cog: bool = True) -> Path:
    """Write a 2D (rows, cols) or 3D (rows, cols, bands) array.

    uint8 arrays with 3 or 4 bands are written as RGB / RGBA.
    """
    path = Path(path)
    arr = np.ascontiguousarray(data)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    rows, cols, bands = arr.shape
    dt = arr.dtype
    if dt.byteorder == ">":
        arr = arr.astype(dt.newbyteorder("<"))
        dt = arr.dtype
    tiles_across = (cols + TILE - 1) // TILE
    tiles_down = (rows + TILE - 1) // TILE

    def tile_bytes(k: int) -> bytes:
        tr, tc = divmod(k, tiles_across)
        block = arr[tr * TILE : (tr + 1) * TILE, tc * TILE : (tc + 1) * TILE]
        if block.shape[0] != TILE or block.shape[1] != TILE:
            pad = np.zeros((TILE, TILE, bands), dtype=dt)
            if geo.nodata is not None and dt.kind == "f":
                pad[:] = geo.nodata
            pad[: block.shape[0], : block.shape[1]] = block
            block = pad
        raw = np.ascontiguousarray(block).tobytes()
        return zlib.compress(raw, 6) if compress else raw

    n_tiles = tiles_across * tiles_down
    if threads > 1 and n_tiles > 1:
        with ThreadPoolExecutor(max_workers=threads) as ex:
            blobs = list(ex.map(tile_bytes, range(n_tiles)))
    else:
        blobs = [tile_bytes(k) for k in range(n_tiles)]

    rgb = dt == np.uint8 and bands in (3, 4)
    tags = [
        _tag(256, 4, cols),
        _tag(257, 4, rows),
        _tag(258, 3, [dt.itemsize * 8] * bands),
        _tag(259, 3, 8 if compress else 1),
        _tag(262, 3, 2 if rgb else 1),
        _tag(277, 3, bands),
        _tag(284, 3, 1),
        _tag(322, 4, TILE),
        _tag(323, 4, TILE),
        None,  # 324 TileOffsets, filled below
        _tag(325, 4, [len(b) for b in blobs]),
    ]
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

    # layout: header | tile data | IFD | overflow values
    header_size = 8
    data_size = sum(len(b) for b in blobs)
    offsets = []
    pos = header_size
    for b in blobs:
        offsets.append(pos)
        pos += len(b)
    tags[9] = _tag(324, 4, offsets)
    tags.sort(key=lambda t: t[0])
    ifd_offset = header_size + data_size
    ifd_offset += ifd_offset % 2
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
    tmp = path.with_suffix(path.suffix + ".part")
    with open(tmp, "wb") as fh:
        fh.write(struct.pack("<2sHI", b"II", 42, ifd_offset))
        for b in blobs:
            fh.write(b)
        if (header_size + data_size) % 2:
            fh.write(b"\0")
        fh.write(struct.pack("<H", len(tags)))
        for e in entries:
            fh.write(e)
        fh.write(struct.pack("<I", 0))
        fh.write(overflow)
    if cog and _to_cog(tmp, path):
        tmp.unlink(missing_ok=True)
    else:
        tmp.replace(path)
    return path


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

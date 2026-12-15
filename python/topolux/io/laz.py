"""LAZ and COPC point clouds (LAS 1.4, point format 7: XYZ, RGB, classification).

LAZ compression is done by ``lazrs`` (MIT). COPC (Cloud Optimized Point Cloud,
https://copc.io) is a LAZ file whose points are ordered by an octree, one
compressed chunk per node, with the node table at the end; viewers and GIS
programs read only the nodes they need, so very large clouds open at once
(QGIS, CloudCompare, potree, PDAL, laspy). The octree levels come from
:func:`topolux.accel.octree_levels`.
"""

from __future__ import annotations

import struct
from datetime import date

import numpy as np

from topolux import accel

POINT_FORMAT = 7
RECORD_LEN = 36
HEADER_SIZE = 375
CELLS = 128  # cells per node axis (COPC spacing = node width / 128)
_HEADER = "<4sHH16sBB32s32sHHHIIBHI5I3d3d6dQQIQ15Q"
_VLR = "<H16sHH32s"
_EVLR = "<H16sHQ32s"
_COPC_INFO = "<5d2Q2d11Q"
_ENTRY = "<4iQii"

POINT_DTYPE = np.dtype([("X", "<i4"), ("Y", "<i4"), ("Z", "<i4"), ("intensity", "<u2"), ("returns", "u1"),
                        ("flags", "u1"), ("classification", "u1"), ("user_data", "u1"), ("scan_angle", "<i2"),
                        ("source_id", "<u2"), ("gps_time", "<f8"), ("red", "<u2"), ("green", "<u2"),
                        ("blue", "<u2")])
assert POINT_DTYPE.itemsize == RECORD_LEN


def _lazrs():
    try:
        import lazrs
    except ImportError as exc:  # pragma: no cover - lazrs is a dependency
        raise RuntimeError("LAZ needs the lazrs package (pip install lazrs)") from exc
    return lazrs


def _quantize(xyz: np.ndarray, offset, scale: float):
    """Integer coordinates and the LAS offset (whole metres) for true = ``xyz + offset``."""
    xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
    off = np.asarray(offset, np.float64).reshape(3)
    las_off = np.floor(off + (xyz.min(axis=0) + xyz.max(axis=0)) / 2 if len(xyz) else off)
    ints = np.rint((xyz + (off - las_off)) / scale)
    if len(ints) and np.abs(ints).max() >= 2**31:
        raise ValueError("cloud too large for LAS int32 coordinates at this scale")
    return ints.astype(np.int32), las_off


def _records(ints, rgb, classification) -> np.ndarray:
    rec = np.zeros(len(ints), POINT_DTYPE)
    rec["X"], rec["Y"], rec["Z"] = ints[:, 0], ints[:, 1], ints[:, 2]
    rec["returns"] = 0x11  # return 1 of 1
    rec["classification"] = 1 if classification is None else np.asarray(classification, np.uint8)
    if rgb is not None:
        c = np.asarray(rgb, np.uint16) * 257  # 8 bit -> 16 bit
        rec["red"], rec["green"], rec["blue"] = c[:, 0], c[:, 1], c[:, 2]
    return rec


def _vlr(user: str, record: int, data: bytes, description: str = "") -> bytes:
    return struct.pack(_VLR, 0, user.encode().ljust(16, b"\0"), record, len(data),
                       description.encode()[:32].ljust(32, b"\0")) + data


def _header(n, offset_points, n_vlr, scale, las_off, lo, hi, evlr_start=0, n_evlr=0, wkt=False) -> bytes:
    today = date.today()
    by_return = [n] + [0] * 14
    head = struct.pack(
        _HEADER, b"LASF", 0, 16 if wkt else 0, b"\0" * 16, 1, 4,
        b"Topolux".ljust(32, b"\0"), b"Topolux".ljust(32, b"\0"),
        today.timetuple().tm_yday, today.year, HEADER_SIZE, offset_points, n_vlr,
        POINT_FORMAT | 0x80, RECORD_LEN, 0, 0, 0, 0, 0, 0,
        scale, scale, scale, *las_off,
        hi[0], lo[0], hi[1], lo[1], hi[2], lo[2],
        0, evlr_start, n_evlr, n, *by_return,
    )
    assert len(head) == HEADER_SIZE
    return head


def _wkt_vlr(crs: str | None) -> bytes:
    if not crs:
        return b""
    from topolux.georef.crs import crs_wkt

    try:
        wkt = crs_wkt(crs)
    except Exception:  # noqa: BLE001 - an unknown CRS leaves the file without one
        wkt = None
    return _vlr("LASF_Projection", 2112, wkt.encode() + b"\0", "OGC WKT") if wkt else b""


def write_laz(path, xyz, rgb=None, offset=(0.0, 0.0, 0.0), scale: float = 0.001, classification=None,
              crs: str | None = None) -> None:
    """LAZ (LAS 1.4, point format 7). ``xyz`` + ``offset`` are the true coordinates."""
    lazrs = _lazrs()
    xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
    ints, las_off = _quantize(xyz, offset, scale)
    rec = _records(ints, rgb, classification)
    true = ints * scale + las_off
    lo = true.min(axis=0) if len(true) else las_off
    hi = true.max(axis=0) if len(true) else las_off
    vlr = lazrs.LazVlr.new_for_compression(POINT_FORMAT, 0)
    vlrs = [_vlr("laszip encoded", 22204, bytes(vlr.record_data()), "lazrs")]
    wkt = _wkt_vlr(crs)
    if wkt:
        vlrs.append(wkt)
    start = HEADER_SIZE + sum(len(v) for v in vlrs)
    with open(path, "wb") as fh:
        fh.write(_header(len(rec), start, len(vlrs), scale, las_off, lo, hi, wkt=bool(wkt)))
        for v in vlrs:
            fh.write(v)
        comp = lazrs.LasZipCompressor(fh, vlr)
        for i in range(0, len(rec), 1_000_000):
            comp.compress_many(rec[i:i + 1_000_000].tobytes())
        comp.done()


def octree(true_xyz: np.ndarray, max_points_per_leaf: int = 100_000, seed: int = 0):
    """COPC octree of points (true coordinates).

    Returns ``(center, halfsize, depth, order, keys)``: the cube, the deepest level,
    the claim order of the points and the node key (level, x, y, z) of each point
    in that order.
    """
    p = np.asarray(true_xyz, np.float64).reshape(-1, 3)
    n = len(p)
    lo, hi = (p.min(axis=0), p.max(axis=0)) if n else (np.zeros(3), np.ones(3))
    center = (lo + hi) / 2
    half = max(float((hi - lo).max()) / 2, 1e-3) * (1 + 1e-9) + 1e-6
    # deep enough that a leaf holds about max_points_per_leaf points of a surface, at most 14 levels
    depth = 0
    while depth < 14 and n / 4**depth > max_points_per_leaf and (2 * half / CELLS) / 2**depth > 1e-3:
        depth += 1
    grid = CELLS << depth
    cells = np.floor((p - (center - half)) / (2 * half) * grid).clip(0, grid - 1).astype(np.int32)
    order = np.random.default_rng(seed).permutation(n)
    cells = cells[order]
    level = accel.octree_levels(cells, depth).astype(np.int64)
    shift = depth - level + 7
    keys = np.column_stack([level, cells[:, 0] >> shift, cells[:, 1] >> shift, cells[:, 2] >> shift]).astype(np.int32)
    return center, half, depth, order, keys


def write_copc(path, xyz, rgb=None, offset=(0.0, 0.0, 0.0), scale: float = 0.001, classification=None,
               crs: str | None = None, max_points_per_leaf: int = 100_000) -> dict:
    """COPC file (``.copc.laz``). ``xyz`` + ``offset`` are the true coordinates.

    Returns a summary: points, nodes, depth.
    """
    lazrs = _lazrs()
    xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
    ints, las_off = _quantize(xyz, offset, scale)
    true = ints * scale + las_off
    center, half, depth, order, keys = octree(true, max_points_per_leaf)
    # node order: by level, then x, y, z
    node_sort = np.lexsort((keys[:, 3], keys[:, 2], keys[:, 1], keys[:, 0]))
    pts = order[node_sort]
    k = keys[node_sort]
    if len(k):
        starts = np.flatnonzero(np.r_[True, np.any(k[1:] != k[:-1], axis=1)])
    else:
        starts = np.zeros(0, np.int64)
    ends = np.r_[starts[1:], len(k)]
    rec = _records(ints, rgb, classification)
    lo = true.min(axis=0) if len(true) else las_off
    hi = true.max(axis=0) if len(true) else las_off
    vlr = lazrs.LazVlr.new_for_compression(POINT_FORMAT, 0, True)
    info_len = struct.calcsize(_COPC_INFO)
    vlrs = [_vlr("copc", 1, b"\0" * info_len, "COPC info"),
            _vlr("laszip encoded", 22204, bytes(vlr.record_data()), "lazrs")]
    wkt = _wkt_vlr(crs)
    if wkt:
        vlrs.append(wkt)
    start = HEADER_SIZE + sum(len(v) for v in vlrs)
    entries = []
    with open(path, "w+b") as fh:
        fh.write(b"\0" * start)
        comp = lazrs.LasZipCompressor(fh, vlr)
        for s, e in zip(starts, ends):
            chunk = rec[pts[s:e]]
            for i in range(0, len(chunk), 1_000_000):
                comp.compress_many(chunk[i:i + 1_000_000].tobytes())
            comp.finish_current_chunk()
            entries.append((k[s], e - s))
        comp.done()
        # chunk offsets: the laszip chunk table, read back
        fh.flush()
        fh.seek(start)
        table_at = struct.unpack("<q", fh.read(8))[0]
        fh.seek(table_at)
        table = lazrs.read_chunk_table_only(fh, vlr)
        fh.seek(0, 2)
        offset_chunk = start + 8
        page = bytearray()
        for (key, count), (t_count, t_bytes) in zip(entries, table):
            assert t_count == count
            page += struct.pack(_ENTRY, *map(int, key), offset_chunk, int(t_bytes), int(count))
            offset_chunk += int(t_bytes)
        if not entries:  # empty cloud: a root node without points
            page += struct.pack(_ENTRY, 0, 0, 0, 0, 0, 0, 0)
        evlr_start = fh.tell()
        fh.write(struct.pack(_EVLR, 0, b"copc".ljust(16, b"\0"), 1000, len(page),
                             b"EPT hierarchy".ljust(32, b"\0")))
        root_offset = fh.tell()
        fh.write(page)
        info = struct.pack(_COPC_INFO, *center, half, 2 * half / CELLS, root_offset, len(page), 0.0, 0.0,
                           *([0] * 11))
        vlrs[0] = _vlr("copc", 1, info, "COPC info")
        fh.seek(0)
        fh.write(_header(len(rec), start, len(vlrs), scale, las_off, lo, hi, evlr_start, 1, wkt=bool(wkt)))
        for v in vlrs:
            fh.write(v)
    return {"points": int(len(rec)), "nodes": len(entries), "depth": int(depth)}


def read_laz(path, with_classification: bool = False):
    """Read a LAZ or COPC file written by Topolux (point format 6, 7 or 8).

    Returns ``(xyz, rgb)``, or ``(xyz, rgb, classification)``; rgb is 8 bit.
    """
    lazrs = _lazrs()
    with open(path, "rb") as fh:
        raw = fh.read(HEADER_SIZE)
        vals = struct.unpack_from(_HEADER, raw)
        raw += fh.read(max(vals[11] - HEADER_SIZE, 0))
    offset_points, n_vlr, fmt, rec_len = vals[11], vals[12], vals[13] & 0x3F, vals[14]
    if fmt not in (6, 7, 8):
        raise ValueError(f"point format {fmt} is not supported")
    scale, off = np.array(vals[21:24]), np.array(vals[24:27])
    n = vals[36]
    pos, laz = vals[10], None
    for _ in range(n_vlr):
        _, user, record, length, _ = struct.unpack_from(_VLR, raw, pos)
        pos += struct.calcsize(_VLR)
        if user.rstrip(b"\0") == b"laszip encoded" and record == 22204:
            laz = raw[pos:pos + length]
        pos += length
    if laz is None:
        raise ValueError("not a LAZ file")
    out = bytearray(n * rec_len)
    with open(path, "rb") as fh:
        fh.seek(offset_points)
        dec = lazrs.LasZipDecompressor(fh, laz)  # the chunk table offset is a file position
        view = memoryview(out)
        step = 1_000_000 * rec_len
        for i in range(0, len(out), step):
            dec.decompress_many(view[i:i + step])
    dt = np.dtype(POINT_DTYPE.descr[:11] + ([("red", "<u2"), ("green", "<u2"), ("blue", "<u2")] if fmt >= 7 else [])
                  + ([("rest", f"V{rec_len - (36 if fmt >= 7 else 30)}")] if rec_len > (36 if fmt >= 7 else 30)
                     else []))
    rec = np.frombuffer(bytes(out), dt, count=n)
    xyz = np.stack([rec["X"], rec["Y"], rec["Z"]], axis=1) * scale + off
    rgb = ((np.stack([rec["red"], rec["green"], rec["blue"]], axis=1) // 257).astype(np.uint8) if fmt >= 7
           else np.zeros((n, 3), np.uint8))
    if with_classification:
        return xyz, rgb, rec["classification"].copy()
    return xyz, rgb


def las_to_laz(las_path, laz_path, crs: str | None = None, block: int = 2_000_000) -> int:
    """Compress a LAS file written by Topolux (point format 2) to LAZ, a block of points at a time.

    Memory use stays at about ``block`` points whatever the size of the file. Returns the point count.
    """
    from topolux.io.pointcloud import _LAS2_DTYPE, las_info

    lazrs = _lazrs()
    info = las_info(las_path)
    if info["format"] != 2:
        raise ValueError("only point format 2 LAS files are supported")
    n = int(info["points"])
    src = np.memmap(las_path, dtype=_LAS2_DTYPE, mode="r", offset=info["point_offset"], shape=(n,)) if n else None
    scale = float(info["scale"][0])
    vlr = lazrs.LazVlr.new_for_compression(POINT_FORMAT, 0)
    vlrs = [_vlr("laszip encoded", 22204, bytes(vlr.record_data()), "lazrs")]
    wkt = _wkt_vlr(crs)
    if wkt:
        vlrs.append(wkt)
    start = HEADER_SIZE + sum(len(v) for v in vlrs)
    lo, hi = (info["min"], info["max"]) if n else (info["offset"], info["offset"])
    with open(laz_path, "wb") as fh:
        fh.write(_header(n, start, len(vlrs), scale, info["offset"], lo, hi, wkt=bool(wkt)))
        for v in vlrs:
            fh.write(v)
        comp = lazrs.LasZipCompressor(fh, vlr)
        for i in range(0, n, block):
            part = src[i:i + block]
            rec = np.zeros(len(part), POINT_DTYPE)
            for f in ("X", "Y", "Z", "intensity", "classification", "red", "green", "blue"):
                rec[f] = part[f]
            rec["returns"] = 0x11
            comp.compress_many(rec.tobytes())
        comp.done()
    return n

"""Fast point cloud I/O (PLY and LAS 1.2) with NumPy structured arrays."""

from __future__ import annotations

import struct
from datetime import date

import numpy as np

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


def write_ply(path, xyz: np.ndarray, rgb: np.ndarray | None = None, comments=()) -> None:
    """Binary little-endian PLY with double coordinates and optional colours."""
    xyz = np.asarray(xyz, dtype=np.float64)
    fields = [("x", "<f8"), ("y", "<f8"), ("z", "<f8")]
    if rgb is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    arr = np.empty(len(xyz), dtype=fields)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if rgb is not None:
        rgb = np.asarray(rgb, dtype=np.uint8)
        arr["red"], arr["green"], arr["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    head = ["ply", "format binary_little_endian 1.0"]
    head += [f"comment {c}" for c in comments]
    head += [f"element vertex {len(arr)}", "property double x", "property double y", "property double z"]
    if rgb is not None:
        head += ["property uchar red", "property uchar green", "property uchar blue"]
    head.append("end_header")
    with open(path, "wb") as fh:
        fh.write(("\n".join(head) + "\n").encode())
        arr.tofile(fh)


def read_ply(path):
    """Read the vertex element of a PLY file.

    Returns (xyz float64 (N, 3), rgb uint8 (N, 3) or None, comments).
    Binary files are memory-mapped, so large clouds load quickly.
    """
    with open(path, "rb") as fh:
        if fh.readline().strip() != b"ply":
            raise ValueError(f"{path}: not a PLY file")
        fmt, comments, props, n_vertex, in_vertex = None, [], [], 0, False
        while True:
            line = fh.readline()
            if not line:
                raise ValueError(f"{path}: truncated header")
            s = line.decode("ascii", errors="ignore").strip()
            if s == "end_header":
                break
            p = s.split()
            if not p:
                continue
            if p[0] == "format":
                fmt = p[1]
            elif p[0] == "comment":
                comments.append(s[8:])
            elif p[0] == "element":
                in_vertex = p[1] == "vertex"
                if in_vertex:
                    n_vertex = int(p[2])
                elif n_vertex and not props:
                    raise ValueError(f"{path}: vertex element has no properties")
            elif p[0] == "property" and in_vertex:
                if p[1] == "list":
                    raise ValueError(f"{path}: list properties in vertex element are not supported")
                props.append((p[2], _PLY_TYPES[p[1]]))
        offset = fh.tell()
    if fmt == "ascii":
        data = np.loadtxt(path, skiprows=_header_lines(path), max_rows=n_vertex, ndmin=2)
        names = [n for n, _ in props]
        get = lambda n: data[:, names.index(n)]  # noqa: E731
    else:
        endian = "<" if fmt == "binary_little_endian" else ">"
        dt = np.dtype([(n, endian + t) for n, t in props])
        data = np.memmap(path, dtype=dt, mode="r", offset=offset, shape=(n_vertex,))
        get = lambda n: data[n]  # noqa: E731
    names = [n for n, _ in props]
    xyz = np.stack([np.asarray(get(k), dtype=np.float64) for k in ("x", "y", "z")], axis=1)
    rgb = None
    if all(c in names for c in ("red", "green", "blue")):
        rgb = np.stack([np.asarray(get(c)) for c in ("red", "green", "blue")], axis=1).astype(np.uint8)
    return xyz, rgb, comments


def _header_lines(path) -> int:
    with open(path, "rb") as fh:
        for i, line in enumerate(fh, 1):
            if line.strip() == b"end_header":
                return i
    raise ValueError("no end_header")


def write_las(path, xyz: np.ndarray, rgb: np.ndarray | None = None, offset=(0.0, 0.0, 0.0),
              scale: float = 0.001, classification: np.ndarray | None = None) -> None:
    """LAS 1.2, point format 2 (XYZ + RGB). ``xyz`` + ``offset`` are the true coordinates.

    ``classification`` holds ASPRS codes per point (1 unclassified, 2 ground).
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    off = np.asarray(offset, dtype=np.float64)
    true_min = xyz.min(axis=0) + off if len(xyz) else off
    true_max = xyz.max(axis=0) + off if len(xyz) else off
    las_off = np.floor(off)  # integer offset keeps scaled ints small
    ints = np.rint((xyz + (off - las_off)) / scale).astype(np.int64)
    if len(ints) and (np.abs(ints).max() >= 2**31):
        raise ValueError("coordinates too far from the offset for LAS int32 storage")
    rec = np.zeros(
        len(xyz),
        dtype=[("X", "<i4"), ("Y", "<i4"), ("Z", "<i4"), ("intensity", "<u2"), ("flags", "u1"),
               ("classification", "u1"), ("scan_angle", "i1"), ("user_data", "u1"), ("source_id", "<u2"),
               ("red", "<u2"), ("green", "<u2"), ("blue", "<u2")],
    )
    rec["X"], rec["Y"], rec["Z"] = ints[:, 0], ints[:, 1], ints[:, 2]
    rec["flags"] = 0b00001001  # return 1 of 1
    rec["classification"] = 1 if classification is None else np.asarray(classification, np.uint8)
    if rgb is not None:
        c = np.asarray(rgb, dtype=np.uint16) * 257  # 8 bit -> 16 bit
        rec["red"], rec["green"], rec["blue"] = c[:, 0], c[:, 1], c[:, 2]
    today = date.today()
    header = struct.pack(
        "<4sHHIHH8sBB32s32sHHHIIBHI5I3d3d6d",
        b"LASF", 0, 0, 0, 0, 0, b"\0" * 8, 1, 2,
        b"Topolux".ljust(32, b"\0"), b"Topolux".ljust(32, b"\0"),
        today.timetuple().tm_yday, today.year, 227, 227, 0, 2, 26, len(rec),
        len(rec), 0, 0, 0, 0,
        scale, scale, scale, *las_off,
        true_max[0], true_min[0], true_max[1], true_min[1], true_max[2], true_min[2],
    )
    assert len(header) == 227
    with open(path, "wb") as fh:
        fh.write(header)
        rec.tofile(fh)


def read_las(path, with_classification: bool = False):
    """Read a LAS 1.2 point format 2 file written by :func:`write_las`.

    Returns ``(xyz, rgb)``, or ``(xyz, rgb, classification)``.
    """
    with open(path, "rb") as fh:
        head = fh.read(227)
    vals = struct.unpack("<4sHHIHH8sBB32s32sHHHIIBHI5I3d3d6d", head)
    offset_to_points, fmt, rec_len, n = vals[14], vals[16], vals[17], vals[18]
    scale = np.array(vals[24:27])
    off = np.array(vals[27:30])
    if fmt != 2:
        raise ValueError("only point format 2 is supported")
    dt = np.dtype([("X", "<i4"), ("Y", "<i4"), ("Z", "<i4"), ("intensity", "<u2"), ("flags", "u1"),
                   ("classification", "u1"), ("rest", f"V{rec_len - 12 - 4 - 6}"),
                   ("red", "<u2"), ("green", "<u2"), ("blue", "<u2")])
    rec = np.fromfile(path, dtype=dt, count=n, offset=offset_to_points)
    xyz = np.stack([rec["X"], rec["Y"], rec["Z"]], axis=1) * scale + off
    rgb = (np.stack([rec["red"], rec["green"], rec["blue"]], axis=1) // 257).astype(np.uint8)
    if with_classification:
        return xyz, rgb, rec["classification"].copy()
    return xyz, rgb

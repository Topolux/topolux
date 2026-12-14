"""Well-known binary geometry and the GeoPackage geometry blob."""

from __future__ import annotations

import struct

import numpy as np

from topolux.vector.model import Feature, close_ring

_CODES = {"Point": 1, "LineString": 2, "Polygon": 3}


def to_wkb(f: Feature, z: bool) -> bytes:
    dim = 3 if z else 2

    def coords(a):
        a = np.asarray(a, np.float64)
        if a.shape[1] < dim:
            a = np.hstack([a, np.zeros((len(a), dim - a.shape[1]))])
        return np.ascontiguousarray(a[:, :dim], "<f8").tobytes()

    head = struct.pack("<BI", 1, _CODES[f.kind] + (1000 if z else 0))
    if f.kind == "Point":
        return head + coords(f.parts[0][:1])
    if f.kind == "LineString":
        p = f.parts[0]
        return head + struct.pack("<I", len(p)) + coords(p)
    out = [head, struct.pack("<I", len(f.parts))]
    for ring in f.parts:
        ring = np.vstack([ring, ring[:1]])  # WKB rings repeat the first vertex
        out += [struct.pack("<I", len(ring)), coords(ring)]
    return b"".join(out)


def gpkg_blob(f: Feature, srs_id: int, z: bool) -> bytes:
    x0, y0, x1, y1 = f.bounds()
    return b"GP" + struct.pack("<BBi4d", 0, 0b011, srs_id, x0, x1, y0, y1) + to_wkb(f, z)


class _Reader:
    def __init__(self, data: bytes, pos: int = 0):
        self.data, self.pos = data, pos

    def take(self, fmt: str):
        vals = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += struct.calcsize(fmt)
        return vals

    def coords(self, n: int, dim: int, end: str) -> np.ndarray:
        a = np.frombuffer(self.data, dtype=end + "f8", count=n * dim, offset=self.pos).reshape(n, dim)
        self.pos += 8 * n * dim
        return a.astype(np.float64)


def parse_wkb(data: bytes, pos: int = 0, props: dict | None = None) -> list[Feature]:
    """Features of a WKB geometry (ISO and extended WKB; multi parts become one feature each)."""
    r = _Reader(data, pos)
    return _geometry(r, props or {})


def _geometry(r: _Reader, props: dict) -> list[Feature]:
    (order,) = r.take("B")
    end = "<" if order == 1 else ">"
    (code,) = r.take(end + "I")
    has_z = bool(code & 0x80000000)
    has_m = bool(code & 0x40000000)
    code &= 0x0FFFFFFF
    if code >= 1000:
        has_z = has_z or (code // 1000) in (1, 3)
        has_m = has_m or (code // 1000) in (2, 3)
        code %= 1000
    dim = 2 + has_z + has_m

    def pts(n):
        a = r.coords(n, dim, end)
        return a[:, :3] if has_z else a[:, :2]

    if code == 1:
        p = pts(1)
        return [] if np.isnan(p).all() else [Feature("Point", [p], dict(props))]
    if code == 2:
        (n,) = r.take(end + "I")
        return [Feature("LineString", [pts(n)], dict(props))]
    if code == 3:
        (nr,) = r.take(end + "I")
        rings = []
        for _ in range(nr):
            (n,) = r.take(end + "I")
            rings.append(close_ring(pts(n)))
        return [Feature("Polygon", rings, dict(props))] if rings else []
    if code in (4, 5, 6, 7):
        (n,) = r.take(end + "I")
        out = []
        for _ in range(n):
            out += _geometry(r, props)
        return out
    raise ValueError(f"unsupported WKB geometry type {code}")


def parse_gpkg_blob(blob: bytes, props: dict | None = None) -> list[Feature]:
    if blob is None:
        return []
    blob = bytes(blob)
    if blob[:2] != b"GP":
        return parse_wkb(blob, 0, props)
    flags = blob[3]
    if flags & 0b10000:  # empty geometry
        return []
    env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}.get((flags >> 1) & 0b111, 0)
    return parse_wkb(blob, 8 + env, props)

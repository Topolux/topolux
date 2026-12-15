"""ESRI shapefile writer (``.shp``, ``.shx``, ``.dbf``, ``.prj``, ``.cpg``).

Shapefiles are still what most tractor terminals and farm software read for
application maps, so Topolux writes them without extra dependencies. One file
holds one geometry type; heights are written as PointZ, PolyLineZ or PolygonZ
when every feature has them.
"""

from __future__ import annotations

import datetime as _dt
import re
import struct
from pathlib import Path

import numpy as np

from topolux.vector.model import Feature, Layer, ring_area

_TYPES = {("Point", False): 1, ("LineString", False): 3, ("Polygon", False): 5,
          ("Point", True): 11, ("LineString", True): 13, ("Polygon", True): 15}


def _rings(f: Feature) -> list[np.ndarray]:
    """Closed rings, outer clockwise and holes counter-clockwise, as the format wants."""
    out = []
    for i, r in enumerate(f.parts):
        r = np.asarray(r, float)
        if len(r) and not np.allclose(r[0, :2], r[-1, :2], rtol=0.0, atol=1e-12):
            r = np.vstack([r, r[:1]])
        clockwise = ring_area(r[:-1, :2]) < 0
        if clockwise != (i == 0):
            r = r[::-1]
        out.append(r)
    return out


def _parts(f: Feature) -> list[np.ndarray]:
    return _rings(f) if f.kind == "Polygon" else [np.asarray(p, float) for p in f.parts]


def _record(f: Feature, shape_type: int, z: bool) -> bytes:
    if f.kind == "Point":
        p = f.parts[0][0]
        if z:
            return struct.pack("<i4d", shape_type, p[0], p[1], p[2], 0.0)
        return struct.pack("<i2d", shape_type, p[0], p[1])
    parts = _parts(f)
    pts = np.vstack(parts)
    starts = np.cumsum([0] + [len(p) for p in parts[:-1]]).astype(int)
    out = struct.pack("<i4d2i", shape_type, pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max(),
                      len(parts), len(pts))
    out += struct.pack(f"<{len(parts)}i", *starts)
    out += np.ascontiguousarray(pts[:, :2], "<f8").tobytes()
    if z:
        out += struct.pack("<2d", pts[:, 2].min(), pts[:, 2].max())
        out += np.ascontiguousarray(pts[:, 2], "<f8").tobytes()
        out += struct.pack("<2d", 0.0, 0.0) + np.zeros(len(pts), "<f8").tobytes()
    return out


def _header(shape_type: int, length_words: int, box) -> bytes:
    return (struct.pack(">7i", 9994, 0, 0, 0, 0, 0, length_words)
            + struct.pack("<2i", 1000, shape_type) + struct.pack("<8d", *box))


def _field_names(names: list[str]) -> list[str]:
    out, used = [], set()
    for n in names:
        base = re.sub(r"[^A-Za-z0-9_]", "_", n)[:10] or "field"
        name, k = base, 1
        while name.upper() in used:
            suffix = str(k)
            name = base[: 10 - len(suffix)] + suffix
            k += 1
        used.add(name.upper())
        out.append(name)
    return out


def _dbf(path: Path, layer: Layer) -> None:
    fields = dict(layer.fields)
    for f in layer.features:
        for k, v in f.props.items():
            if k not in fields:
                fields[k] = "INTEGER" if isinstance(v, (bool, int)) else "REAL" if isinstance(v, float) else "TEXT"
    keys = list(fields)
    specs = []
    for k in keys:
        t = fields[k].upper()
        if t == "INTEGER":
            specs.append(("N", 18, 0))
        elif t == "REAL":
            specs.append(("N", 19, 6))
        else:
            width = max([1] + [len(str(f.props.get(k, "") or "").encode("utf-8")) for f in layer.features])
            specs.append(("C", min(254, width), 0))
    names = _field_names(keys)
    rec_len = 1 + sum(s[1] for s in specs)
    today = _dt.date.today()
    head = struct.pack("<B3BIHH20x", 3, today.year - 1900, today.month, today.day, len(layer.features),
                       32 + 32 * len(keys) + 1, rec_len)
    for name, (t, width, dec) in zip(names, specs, strict=True):
        head += struct.pack("<11sc4xBB14x", name.encode("ascii"), t.encode("ascii"), width, dec)
    body = bytearray(head + b"\r")
    for f in layer.features:
        body += b" "
        for k, (t, width, dec) in zip(keys, specs, strict=True):
            v = f.props.get(k)
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                text = b""
            elif t == "N":
                text = (f"{int(v)}" if dec == 0 else f"{float(v):.{dec}f}").encode("ascii")
                if len(text) > width:  # keep what fits: drop decimals before refusing
                    text = f"{float(v):.{max(0, width - len(str(int(v))) - 1)}f}".encode("ascii")[:width]
            else:
                text = str(v).encode("utf-8")[:width]
            body += text.rjust(width) if t == "N" else text.ljust(width)
    body += b"\x1a"
    path.write_bytes(bytes(body))


def _prj(crs: str | None) -> str | None:
    if not crs:
        return None
    try:
        import pyproj

        c = pyproj.CRS.from_user_input(crs)
        return c.to_wkt("WKT1_ESRI") or c.to_wkt("WKT1_GDAL")
    except Exception:  # noqa: BLE001 - a local frame has no definition
        return None


def write_shapefile(path: str | Path, layer: Layer) -> Path:
    """Write one layer of points, lines or polygons; ``path`` is the ``.shp`` file."""
    path = Path(path).with_suffix(".shp")
    kinds = {f.kind for f in layer.features}
    if len(kinds) > 1:
        raise ValueError(f"layer {layer.name!r} mixes {', '.join(sorted(kinds))}; a shapefile holds one type")
    kind = kinds.pop() if kinds else "Point"
    z = bool(layer.features) and all(f.has_z for f in layer.features)
    st = _TYPES[(kind, z)]
    recs = [_record(f, st, z) for f in layer.features]
    if layer.features:
        allp = np.vstack([np.vstack(f.parts)[:, :3] if z else np.vstack(f.parts)[:, :2] for f in layer.features])
        box = [allp[:, 0].min(), allp[:, 1].min(), allp[:, 0].max(), allp[:, 1].max()]
        box += [allp[:, 2].min(), allp[:, 2].max()] if z else [0.0, 0.0]
    else:
        box = [0.0] * 4 + [0.0, 0.0]
    box += [0.0, 0.0]
    path.parent.mkdir(parents=True, exist_ok=True)
    shp = bytearray()
    shx = bytearray()
    offset = 50  # words
    for i, r in enumerate(recs, 1):
        shp += struct.pack(">2i", i, len(r) // 2) + r
        shx += struct.pack(">2i", offset, len(r) // 2)
        offset += 4 + len(r) // 2
    path.write_bytes(_header(st, 50 + len(shp) // 2, box) + bytes(shp))
    path.with_suffix(".shx").write_bytes(_header(st, 50 + len(shx) // 2, box) + bytes(shx))
    _dbf(path.with_suffix(".dbf"), layer)
    path.with_suffix(".cpg").write_text("UTF-8", encoding="ascii")
    prj = _prj(layer.crs)
    if prj:
        path.with_suffix(".prj").write_text(prj, encoding="ascii")
    else:
        path.with_suffix(".prj").unlink(missing_ok=True)
    return path


def read_shapefile(path: str | Path) -> list[Layer]:
    """Points, lines and polygons of a shapefile with its attributes (for checks and imports)."""
    path = Path(path).with_suffix(".shp")
    data = path.read_bytes()
    feats: list[Feature] = []
    pos = 100
    while pos + 8 <= len(data):
        _, words = struct.unpack(">2i", data[pos:pos + 8])
        rec = data[pos + 8:pos + 8 + 2 * words]
        pos += 8 + 2 * words
        st = struct.unpack("<i", rec[:4])[0]
        if st == 0:
            feats.append(None)
            continue
        z = st in (11, 13, 15)
        if st in (1, 11):
            x, y = struct.unpack("<2d", rec[4:20])
            p = [x, y, struct.unpack("<d", rec[20:28])[0]] if z else [x, y]
            feats.append(Feature("Point", [[p]]))
            continue
        nparts, npts = struct.unpack("<2i", rec[36:44])
        starts = list(struct.unpack(f"<{nparts}i", rec[44:44 + 4 * nparts])) + [npts]
        o = 44 + 4 * nparts
        xy = np.frombuffer(rec[o:o + 16 * npts], "<f8").reshape(npts, 2)
        if z:
            o += 16 * npts + 16
            zz = np.frombuffer(rec[o:o + 8 * npts], "<f8")
            xy = np.column_stack([xy, zz])
        parts = [xy[starts[i]:starts[i + 1]] for i in range(nparts)]
        if st in (5, 15):
            feats.append(Feature("Polygon", [p[:-1] for p in parts]))
        else:
            feats.append(Feature("LineString", parts[:1]))
    # attributes
    dbf = path.with_suffix(".dbf").read_bytes()
    nrec, hlen, rlen = struct.unpack("<IHH", dbf[4:12])
    fields = []
    o = 32
    while dbf[o] != 0x0D:
        name = dbf[o:o + 11].split(b"\0")[0].decode("ascii")
        fields.append((name, chr(dbf[o + 11]), dbf[o + 16], dbf[o + 17]))
        o += 32
    for i in range(nrec):
        r = dbf[hlen + i * rlen + 1:hlen + (i + 1) * rlen]
        c = 0
        props = {}
        for name, t, width, dec in fields:
            raw = r[c:c + width].decode("utf-8", "replace").strip()
            c += width
            if t == "N":
                props[name] = None if not raw else (int(raw) if dec == 0 else float(raw))
            else:
                props[name] = raw
        if i < len(feats) and feats[i] is not None:
            feats[i].props = props
    crs = None
    prj = path.with_suffix(".prj")
    if prj.exists():
        try:
            import pyproj

            code = pyproj.CRS.from_wkt(prj.read_text()).to_epsg()
            crs = f"EPSG:{code}" if code else None
        except Exception:  # noqa: BLE001
            crs = None
    return [Layer(path.stem, [f for f in feats if f is not None], crs)]

"""LOD2 buildings to CityJSON 2.0, OBJ and 3D DXF.

Each building is a list of faces ``(kind, ring)`` with ``kind`` one of
``ground``, ``wall``, ``roof`` and the ring ``(k, 3)`` in project
coordinates, turned so that its normal points out of the building.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from topolux.extract import geometry as geo

SEMANTICS = {"ground": "GroundSurface", "wall": "WallSurface", "roof": "RoofSurface"}
DXF_LAYERS = {"ground": "LOD2_GROUND", "wall": "LOD2_WALL", "roof": "LOD2_ROOF"}


def _epsg(crs: str | None) -> int | None:
    if not crs:
        return None
    m = re.search(r"EPSG[:/\s]*(?:0/)?(\d{4,6})", str(crs), re.I)
    return int(m.group(1)) if m else None


class _Vertices:
    """Shared vertex list on a millimetre grid."""

    def __init__(self, translate):
        self.t = np.asarray(translate, np.float64)
        self.index: dict[tuple[int, int, int], int] = {}
        self.items: list[tuple[int, int, int]] = []

    def add(self, p) -> int:
        key = tuple(int(v) for v in np.round((np.asarray(p, np.float64)[:3] - self.t) * 1000.0))
        i = self.index.get(key)
        if i is None:
            i = self.index[key] = len(self.items)
            self.items.append(key)
        return i

    def ring(self, r) -> list[int]:
        out = []
        for p in r:
            i = self.add(p)
            if not out or out[-1] != i:
                out.append(i)
        if len(out) > 1 and out[0] == out[-1]:
            out.pop()
        return out


def write_cityjson(path, buildings, crs: str | None = None) -> Path:
    """``buildings`` is a list of dicts with ``id``, ``faces``, ``lod`` and ``attributes``."""
    allp = [r for b in buildings for _, r in b["faces"]]
    lo = np.min([r.min(axis=0) for r in allp], axis=0) if allp else np.zeros(3)
    verts = _Vertices(np.floor(lo))
    objects = {}
    for b in buildings:
        bounds, values = [], []
        surfaces = sorted({SEMANTICS[k] for k, _ in b["faces"]})
        for kind, r in b["faces"]:
            ids = verts.ring(r)
            if len(ids) < 3:
                continue
            bounds.append([ids])
            values.append(surfaces.index(SEMANTICS[kind]))
        objects[str(b["id"])] = {
            "type": "Building",
            "attributes": b.get("attributes", {}),
            "geometry": [{
                "type": "Solid", "lod": str(b.get("lod", "2.2")), "boundaries": [bounds],
                "semantics": {"surfaces": [{"type": t} for t in surfaces], "values": [values]},
            }],
        }
    doc = {
        "type": "CityJSON", "version": "2.0",
        "transform": {"scale": [0.001, 0.001, 0.001], "translate": [float(v) for v in verts.t]},
        "metadata": {"title": "Buildings extracted with Topolux"},
        "CityObjects": objects,
        "vertices": [list(v) for v in verts.items],
    }
    code = _epsg(crs)
    if code:
        doc["metadata"]["referenceSystem"] = f"https://www.opengis.net/def/crs/EPSG/0/{code}"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, separators=(",", ":")))
    return path


def write_obj(path, buildings, origin=None) -> Path:
    """Wavefront OBJ, one object per building, one group per surface kind.

    ``origin`` (default: the lowest corner, rounded down) is subtracted so
    that viewers keep the precision; it is written in a comment.
    """
    allp = [r for b in buildings for _, r in b["faces"]]
    o = np.floor(np.min([r.min(axis=0) for r in allp], axis=0)) if origin is None and allp else \
        np.asarray(origin if origin is not None else (0, 0, 0), np.float64)
    lines = [f"# origin {o[0]:.3f} {o[1]:.3f} {o[2]:.3f} (add to the vertices)"]
    n = 0
    for b in buildings:
        lines.append(f"o building_{b['id']}")
        for kind in ("ground", "wall", "roof"):
            faces = [r for k, r in b["faces"] if k == kind]
            if not faces:
                continue
            lines.append(f"g {kind}")
            for r in faces:
                for p in r:
                    lines.append(f"v {p[0] - o[0]:.3f} {p[1] - o[1]:.3f} {p[2] - o[2]:.3f}")
                lines.append("f " + " ".join(str(n + 1 + i) for i in range(len(r))))
                n += len(r)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def write_dxf(path, buildings) -> Path:
    """3D DXF: every face as 3DFACE triangles on the layers LOD2_ROOF, LOD2_WALL and LOD2_GROUND."""
    import ezdxf

    doc = ezdxf.new("R2013")
    for name, color in (("LOD2_ROOF", 1), ("LOD2_WALL", 7), ("LOD2_GROUND", 8)):
        doc.layers.add(name, color=color)
    msp = doc.modelspace()
    for b in buildings:
        for kind, r in b["faces"]:
            for t in geo.triangulate(r):
                a, c, d = (tuple(float(v) for v in r[i]) for i in t)
                msp.add_3dface([a, c, d, d], dxfattribs={"layer": DXF_LAYERS[kind]})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(path)
    return path


def write(path, buildings, crs: str | None = None) -> Path:
    """By extension: ``.json`` (CityJSON), ``.obj`` or ``.dxf``."""
    ext = Path(path).suffix.lower()
    if ext in (".json", ".cityjson"):
        return write_cityjson(path, buildings, crs)
    if ext == ".obj":
        return write_obj(path, buildings)
    if ext == ".dxf":
        return write_dxf(path, buildings)
    raise ValueError(f"unknown building format {ext!r} (use .json, .obj or .dxf)")

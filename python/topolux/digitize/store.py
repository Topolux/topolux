"""Vector layers drawn on the map and kept with the project.

The project keeps them in ``<workdir>/vectors/layers.json`` in absolute
project coordinates: each layer has a geometry type (points, lines or
polygons), a colour, typed attribute fields and its features. Layers are
exported to GeoPackage, DXF (layer colours kept), GeoJSON or shapefiles and
can be filled from GeoPackage, GeoJSON, KML/KMZ, DXF or shapefiles.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from topolux.core.files import replace_file
from topolux.vector.model import Feature, Layer

GEOMETRIES = ("Point", "LineString", "Polygon")
GEOMETRY_ALIASES = {"point": "Point", "points": "Point", "line": "LineString", "lines": "LineString",
                    "linestring": "LineString", "polygon": "Polygon", "polygons": "Polygon", "area": "Polygon"}
FIELD_TYPES = ("TEXT", "INTEGER", "REAL")
MIN_VERTICES = {"Point": 1, "LineString": 2, "Polygon": 3}
EXPORT_SUFFIXES = (".gpkg", ".dxf", ".geojson", ".json", ".shp")
PALETTE = ("#ffb020", "#3fa7ff", "#ff5a5f", "#5fd068", "#c77dff", "#00c2c7", "#ff8fab", "#f4e04d")


def geometry_name(text: str) -> str:
    g = GEOMETRY_ALIASES.get(str(text).lower(), text)
    if g not in GEOMETRIES:
        raise ValueError(f"unknown geometry {text!r} (use point, line or polygon)")
    return g


def convert(value, ftype: str):
    """A value as the field type wants it; empty text is no value."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if ftype == "INTEGER":
        if isinstance(value, str):
            value = value.strip().replace(",", ".")
            f = float(value)
            if not f.is_integer():
                raise ValueError(f"{value!r} is not a whole number")
            return int(f)
        return int(value)
    if ftype == "REAL":
        v = float(value.strip().replace(",", ".")) if isinstance(value, str) else float(value)
        return v if math.isfinite(v) else None
    return str(value)


def _type_of(v) -> str:
    return "INTEGER" if isinstance(v, (bool, int)) else "REAL" if isinstance(v, float) else "TEXT"


@dataclass
class VectorFeature:
    """One point, line or polygon (``parts``: the vertices, or the rings of a polygon) and its attributes."""

    id: int
    parts: list[np.ndarray]
    props: dict = field(default_factory=dict)

    @property
    def coords(self) -> np.ndarray:
        return self.parts[0]

    @property
    def has_z(self) -> bool:
        return all(p.shape[1] >= 3 and np.isfinite(p[:, 2]).all() for p in self.parts)


@dataclass
class VectorLayer:
    name: str
    geometry: str
    color: str = PALETTE[0]
    fields: dict[str, str] = field(default_factory=dict)
    features: list[VectorFeature] = field(default_factory=list)

    def get(self, fid: int) -> VectorFeature:
        for f in self.features:
            if f.id == fid:
                return f
        raise KeyError(f"layer {self.name!r} has no feature {fid}")

    def next_id(self) -> int:
        return max((f.id for f in self.features), default=0) + 1

    def to_layer(self, crs: str | None) -> Layer:
        feats = []
        for f in self.features:
            parts = f.parts if f.has_z else [p[:, :2] for p in f.parts]
            feats.append(Feature(self.geometry, parts, {"fid": f.id, **{k: f.props.get(k) for k in self.fields}}))
        return Layer(self.name, feats, crs, {"fid": "INTEGER", **self.fields})


def _parts(geometry: str, parts) -> list[np.ndarray]:
    try:
        whole = np.asarray(parts, np.float64)
    except ValueError:  # rings of different lengths
        whole = None
    if whole is not None and whole.ndim == 1:  # one vertex
        parts = [whole[None, :]]
    elif whole is not None and whole.ndim == 2:  # one vertex list
        parts = [whole]
    out = []
    for p in parts:
        a = np.atleast_2d(np.asarray(p, np.float64))
        if a.ndim != 2 or a.shape[1] not in (2, 3):
            raise ValueError("vertices must be (x, y) or (x, y, z)")
        out.append(a)
    if not out:
        raise ValueError("no vertices")
    if geometry == "Point":
        out = [out[0][:1]]
    elif geometry == "LineString":
        out = out[:1]
    else:
        from topolux.vector.model import close_ring

        out = [close_ring(p) for p in out]
    if len(out[0]) < MIN_VERTICES[geometry]:
        raise ValueError(f"a {geometry.lower()} needs at least {MIN_VERTICES[geometry]} vertices")
    if not np.isfinite(out[0][:, :2]).all():
        raise ValueError("a vertex has no x or y")
    return out


def _num(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, np.generic):
        return v.item()
    return v


class VectorStore:
    """The project's vector layers in ``path`` (JSON), saved after every change."""

    def __init__(self, path, crs: str | None = None):
        self.path = Path(path)
        self.crs = crs
        self.layers: list[VectorLayer] = []
        self.stamp = self.file_stamp()
        if self.path.exists():
            d = json.loads(self.path.read_text(encoding="utf-8"))
            self.crs = crs or d.get("crs")
            for ld in d.get("layers", []):
                lay = VectorLayer(ld["name"], ld["geometry"], ld.get("color") or PALETTE[0],
                                  dict(ld.get("fields") or {}))
                for fd in ld.get("features", []):
                    parts = [np.array([[np.nan if v is None else v for v in row] for row in p], np.float64)
                             for p in fd["parts"]]
                    lay.features.append(VectorFeature(int(fd["id"]), parts, dict(fd.get("props") or {})))
                self.layers.append(lay)

    def file_stamp(self):
        """When the file was last written (None: no file yet), to see whether another program changed it."""
        try:
            st = self.path.stat()
        except FileNotFoundError:
            return None
        return st.st_mtime_ns, st.st_size

    def __iter__(self):
        return iter(self.layers)

    def __len__(self):
        return len(self.layers)

    def names(self) -> list[str]:
        return [ly.name for ly in self.layers]

    def layer(self, name: str) -> VectorLayer:
        for ly in self.layers:
            if ly.name == name:
                return ly
        for ly in self.layers:  # a name typed in another case
            if ly.name.lower() == str(name).lower():
                return ly
        raise KeyError(f"no layer {name!r} (have {', '.join(self.names()) or 'none'})")

    def unique_name(self, name: str) -> str:
        taken = {n.lower() for n in self.names()}
        base, k, out = name.strip() or "Layer", 2, name.strip() or "Layer"
        while out.lower() in taken:
            out = f"{base} {k}"
            k += 1
        return out

    # -- layers -------------------------------------------------------------------------
    def add_layer(self, name: str, geometry: str, color: str | None = None, fields: dict | None = None,
                  save: bool = True) -> VectorLayer:
        geometry = geometry_name(geometry)
        if not str(name).strip():
            raise ValueError("a layer needs a name")
        if str(name).strip().lower() in {n.lower() for n in self.names()}:
            raise ValueError(f"there is already a layer {name!r}")
        flds = {}
        for k, t in (fields or {}).items():
            t = str(t).upper()
            if t not in FIELD_TYPES:
                raise ValueError(f"field {k!r}: unknown type {t!r} (use text, integer or real)")
            flds[str(k)] = t
        lay = VectorLayer(str(name).strip(), geometry, color or PALETTE[len(self.layers) % len(PALETTE)], flds)
        self.layers.append(lay)
        if save:
            self.save()
        return lay

    def remove_layer(self, name: str) -> None:
        self.layers.remove(self.layer(name))
        self.save()

    def rename_layer(self, name: str, new: str) -> None:
        lay = self.layer(name)
        if new.strip().lower() != lay.name.lower() and new.strip().lower() in {n.lower() for n in self.names()}:
            raise ValueError(f"there is already a layer {new!r}")
        lay.name = new.strip()
        self.save()

    def set_color(self, name: str, color: str) -> None:
        self.layer(name).color = color
        self.save()

    def add_field(self, name: str, field_name: str, ftype: str = "TEXT") -> None:
        lay = self.layer(name)
        ftype = str(ftype).upper()
        if ftype not in FIELD_TYPES:
            raise ValueError(f"unknown field type {ftype!r} (use text, integer or real)")
        field_name = str(field_name).strip()
        if not field_name or field_name.lower() in ("fid", "geom"):
            raise ValueError(f"{field_name!r} cannot be a field name")
        if field_name.lower() in {k.lower() for k in lay.fields}:
            raise ValueError(f"layer {lay.name!r} already has a field {field_name!r}")
        lay.fields[field_name] = ftype
        self.save()

    def remove_field(self, name: str, field_name: str) -> None:
        lay = self.layer(name)
        lay.fields.pop(field_name)
        for f in lay.features:
            f.props.pop(field_name, None)
        self.save()

    # -- features -----------------------------------------------------------------------
    def add_feature(self, name: str, parts, props: dict | None = None, save: bool = True) -> VectorFeature:
        lay = self.layer(name)
        f = VectorFeature(lay.next_id(), _parts(lay.geometry, parts), {})
        lay.features.append(f)
        for k, v in (props or {}).items():
            if k not in lay.fields:
                lay.fields[k] = _type_of(v)
            f.props[k] = convert(v, lay.fields[k])
        if save:
            self.save()
        return f

    def set_geometry(self, name: str, fid: int, parts) -> None:
        lay = self.layer(name)
        lay.get(fid).parts = _parts(lay.geometry, parts)
        self.save()

    def set_value(self, name: str, fid: int, field_name: str, value) -> None:
        lay = self.layer(name)
        if field_name not in lay.fields:
            raise KeyError(f"layer {lay.name!r} has no field {field_name!r}")
        lay.get(fid).props[field_name] = convert(value, lay.fields[field_name])
        self.save()

    def set_values(self, name: str, values: dict[int, dict], types: dict | None = None) -> None:
        """Several attributes at once (``{fid: {field: value}}``); new fields get ``types`` or their value's type."""
        lay = self.layer(name)
        for fid, row in values.items():
            f = lay.get(fid)
            for k, v in row.items():
                if k not in lay.fields:
                    lay.fields[k] = (types or {}).get(k) or _type_of(v)
                f.props[k] = convert(_num(v), lay.fields[k])
        self.save()

    def remove_feature(self, name: str, fid: int) -> None:
        lay = self.layer(name)
        lay.features.remove(lay.get(fid))
        self.save()

    # -- files --------------------------------------------------------------------------
    def save(self) -> None:
        def plain(p):
            return [[None if not math.isfinite(v) else float(v) for v in row] for row in p]

        d = {"version": 1, "crs": self.crs, "layers": [
            {"name": ly.name, "geometry": ly.geometry, "color": ly.color, "fields": ly.fields,
             "features": [{"id": f.id, "parts": [plain(p) for p in f.parts],
                           "props": {k: _num(v) for k, v in f.props.items()}} for f in ly.features]}
            for ly in self.layers]}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        replace_file(tmp, self.path)
        self.stamp = self.file_stamp()

    def import_file(self, path, frame, name: str | None = None) -> list[str]:
        """Add the features of a vector file as new layers (one per geometry type); returns their names.

        ``frame`` is the project's frame (``crs`` and ``offset``): files with a
        coordinate system are converted to it, files without one (DXF) are taken
        to be in it.
        """
        from topolux.vector.read import read_vector, to_stored

        path = Path(path)
        added = []
        sources = []
        for src in read_vector(path):
            if path.suffix.lower() == ".dxf":  # one layer per DXF layer, heights of 0 taken as none
                for lname in dict.fromkeys(str(f.props.get("layer") or src.name) for f in src.features):
                    feats = [f for f in src.features if str(f.props.get("layer") or src.name) == lname]
                    if all(p.shape[1] < 3 or not np.any(p[:, 2]) for f in feats for p in f.parts):
                        feats = [Feature(f.kind, [p[:, :2] for p in f.parts], {}) for f in feats]
                    else:
                        feats = [Feature(f.kind, f.parts, {}) for f in feats]
                    sources.append(Layer(lname, feats, src.crs, {}))
            else:
                sources.append(src)
        for src in sources:
            for geom in GEOMETRIES:
                feats = [f for f in src.features if f.kind == geom]
                if not feats:
                    continue
                feats = to_stored(feats, src.crs, frame)
                base = name or (src.name if src.name else path.stem)
                many = len({f.kind for f in src.features}) > 1
                if name and len(sources) > 1:
                    base = f"{name} {src.name}"
                lname = self.unique_name(f"{base} ({geom_title(geom)})" if many else base)
                fields = {k: t.upper() for k, t in (src.fields or {}).items() if t.upper() in FIELD_TYPES}
                for f in feats:
                    for k, v in f.props.items():
                        if v is not None and (k not in fields or (fields[k] == "INTEGER" and isinstance(v, float))):
                            fields[k] = "REAL" if fields.get(k) == "INTEGER" else _type_of(v)
                for f in feats:
                    for k in f.props:
                        fields.setdefault(k, "TEXT")
                fields = {k: t for k, t in fields.items() if k.lower() not in ("fid", "geom")}
                lay = self.add_layer(lname, geom, fields=fields, save=False)
                for f in feats:
                    parts = f.parts if geom == "Polygon" else f.parts[:1]
                    nf = VectorFeature(lay.next_id(), _parts(geom, parts), {})
                    for k in fields:
                        try:
                            nf.props[k] = convert(_num(f.props.get(k)), fields[k])
                        except (TypeError, ValueError):
                            nf.props[k] = None
                    lay.features.append(nf)
                added.append(lay.name)
        if not added:
            raise ValueError(f"{path.name}: no points, lines or polygons found")
        self.save()
        return added

    def export(self, path, names: list[str] | None = None) -> Path | list[Path]:
        """Write layers (all, or ``names``) to GeoPackage, DXF, GeoJSON or shapefile, by the file suffix.

        GeoJSON and shapefile hold one layer each: with several layers, one file
        per layer is written next to ``path`` (``<stem>_<layer>``) and the list returned.
        """
        from topolux.vector import write_dxf, write_geojson, write_gpkg
        from topolux.vector.gpkg import _table_name
        from topolux.vector.shapefile import write_shapefile

        path = Path(path)
        suffix = path.suffix.lower()
        if suffix not in EXPORT_SUFFIXES:
            raise ValueError(f"{path.name}: use {', '.join(EXPORT_SUFFIXES)}")
        lays = [self.layer(n) for n in names] if names else list(self.layers)
        if not lays:
            raise ValueError("there are no layers to export")
        out = [ly.to_layer(self.crs) for ly in lays]
        if suffix == ".gpkg":
            return write_gpkg(path, out)
        if suffix == ".dxf":
            return write_dxf(path, out, colors={ly.name: ly.color for ly in lays})
        writer = write_shapefile if suffix == ".shp" else write_geojson
        if len(out) == 1:
            return writer(path, out[0])
        return [writer(path.with_name(f"{path.stem}_{_table_name(ly.name)}{path.suffix}"), ly) for ly in out]


def geom_title(geometry: str) -> str:
    return {"Point": "points", "LineString": "lines", "Polygon": "polygons"}[geometry]

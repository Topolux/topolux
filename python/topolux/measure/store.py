"""Measurements kept with the project, and their export to GIS, CAD and spreadsheet files.

The project keeps its measurements in ``<workdir>/measure/measurements.json``
in absolute project coordinates. Each one stores its vertices, options and
a summary of the results (lengths, areas, volumes); profiles and sections
are worked out again from the height models when they are shown or
exported, so the file stays small.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from topolux.core.files import replace_file
from topolux.vector.model import Feature, Layer

KINDS = ("point", "distance", "area", "profile", "sections", "volume")
GEOMETRY = {"point": "Point", "distance": "LineString", "profile": "LineString", "sections": "LineString",
            "area": "Polygon", "volume": "Polygon"}
TITLES = {"point": "Point", "distance": "Distance", "area": "Area", "profile": "Profile",
          "sections": "Cross-sections", "volume": "Volume"}
MIN_VERTICES = {"point": 1, "distance": 2, "profile": 2, "sections": 2, "area": 3, "volume": 3}
EXPORT_SUFFIXES = (".gpkg", ".csv", ".geojson", ".json", ".dxf")


@dataclass
class Measurement:
    """One measurement: its kind, vertices (absolute project coordinates) and results."""

    kind: str
    coords: np.ndarray
    name: str = ""
    options: dict = field(default_factory=dict)
    result: dict = field(default_factory=dict)
    id: int = 0
    created: str = ""
    source: str = "map"
    details: dict | None = field(default=None, repr=False, compare=False)  # full results, not saved

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown measurement {self.kind!r} (use {', '.join(KINDS)})")
        a = np.atleast_2d(np.asarray(self.coords, np.float64))
        if a.ndim != 2 or a.shape[1] not in (2, 3) or len(a) < MIN_VERTICES[self.kind]:
            raise ValueError(f"a {self.kind} needs at least {MIN_VERTICES[self.kind]} vertices of (x, y[, z])")
        self.coords = a

    @property
    def title(self) -> str:
        return TITLES[self.kind]

    def feature(self) -> Feature:
        """The geometry with the summary as attributes."""
        props = {"id": self.id, "name": self.name, "kind": self.kind}
        props.update({k: v for k, v in self.result.items() if isinstance(v, (int, float, str)) or v is None})
        c = self.coords
        if c.shape[1] == 3 and not np.isfinite(c[:, 2]).all():
            c = c[:, :2]
        geom = GEOMETRY[self.kind]
        return Feature(geom, [c[:1] if geom == "Point" else c], props)

    def to_dict(self) -> dict:
        coords = [[None if not math.isfinite(v) else float(v) for v in row] for row in self.coords]
        return {"id": self.id, "name": self.name, "kind": self.kind, "source": self.source,
                "created": self.created, "coords": coords, "options": self.options, "result": _plain(self.result)}

    @classmethod
    def from_dict(cls, d: dict) -> "Measurement":
        coords = np.array([[np.nan if v is None else v for v in row] for row in d["coords"]], np.float64)
        return cls(d["kind"], coords, d.get("name", ""), dict(d.get("options") or {}), dict(d.get("result") or {}),
                   int(d.get("id", 0)), d.get("created", ""), d.get("source", "map"))


def _plain(v):
    """JSON-safe copy: arrays to lists, NaN and inf to None."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return _plain(v.tolist())
    if isinstance(v, (np.floating, float)):
        return float(v) if math.isfinite(v) else None
    if isinstance(v, np.integer):
        return int(v)
    return v


def summary(result: dict) -> dict:
    """Scalar results only (what is stored and exported as attributes)."""
    out = {}
    for k, v in result.items():
        if isinstance(v, (bool, int, float, str, np.floating, np.integer)) or v is None:
            out[k] = _plain(v)
        elif k == "stats" and isinstance(v, dict):  # profile: per surface
            for name, st in v.items():
                for sk, sv in st.items():
                    out[f"{sk}_{name.lower()}"] = _plain(sv)
    return out


class MeasurementStore:
    """The project's saved measurements (``measurements.json``)."""

    def __init__(self, path: str | Path, crs: str | None = None):
        self.path = Path(path)
        self.crs = crs
        self.items: list[Measurement] = []
        if self.path.exists():
            d = json.loads(self.path.read_text(encoding="utf-8"))
            self.crs = d.get("crs", crs) or crs
            self.items = [Measurement.from_dict(m) for m in d.get("measurements", [])]

    def __iter__(self):
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def get(self, mid: int) -> Measurement:
        for m in self.items:
            if m.id == int(mid):
                return m
        raise KeyError(f"no measurement {mid}")

    def add(self, m: Measurement) -> Measurement:
        m.id = max((x.id for x in self.items), default=0) + 1
        if not m.name:
            m.name = f"{m.title} {m.id}"
        if not m.created:
            m.created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.items.append(m)
        self.save()
        return m

    def update(self, m: Measurement) -> None:
        self.items = [m if x.id == m.id else x for x in self.items]
        self.save()

    def remove(self, mid: int) -> None:
        before = len(self.items)
        self.items = [m for m in self.items if m.id != int(mid)]
        if len(self.items) == before:
            raise KeyError(f"no measurement {mid}")
        self.save()

    def save(self) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": 1, "crs": self.crs,
                                   "measurements": [m.to_dict() for m in self.items]}, indent=1), encoding="utf-8")
        replace_file(tmp, self.path)
        return self.path


# --- export ---------------------------------------------------------------------------


def _layers(items: list[Measurement], crs: str | None) -> list[Layer]:
    groups = {"Point": "points", "LineString": "lines", "Polygon": "polygons"}
    layers = []
    for geom, name in groups.items():
        feats = [m.feature() for m in items if GEOMETRY[m.kind] == geom]
        if not feats:
            continue
        fields = {"id": "INTEGER", "name": "TEXT", "kind": "TEXT"}
        for f in feats:
            for k, v in f.props.items():
                if k not in fields and v is not None:
                    fields[k] = "TEXT" if isinstance(v, str) else "INTEGER" if isinstance(v, bool) else "REAL"
        layers.append(Layer(f"measure_{name}", feats, crs, fields))
    return layers


def _wkt(m: Measurement) -> str:
    c = m.coords
    z = c.shape[1] == 3 and bool(np.isfinite(c[:, 2]).all())

    def pts(a):
        return ", ".join(" ".join(f"{v:.4f}" for v in (row[:3] if z else row[:2])) for row in a)

    tag = " Z" if z else ""
    geom = GEOMETRY[m.kind]
    if geom == "Point":
        return f"POINT{tag} ({pts(c[:1])})"
    if geom == "LineString":
        return f"LINESTRING{tag} ({pts(c)})"
    return f"POLYGON{tag} (({pts(np.vstack([c, c[:1]]))}))"


def write_csv(path: str | Path, items: list[Measurement]) -> Path:
    """One row per measurement: id, name, kind, the results and the geometry as WKT."""
    keys = []
    for m in items:
        for k in m.result:
            if k not in keys and not isinstance(m.result[k], (dict, list)):
                keys.append(k)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "name", "kind", "x", "y", *keys, "wkt"])
        for m in items:
            x, y = m.coords[0, :2]
            vals = [m.result.get(k) for k in keys]
            w.writerow([m.id, m.name, m.kind, f"{x:.4f}", f"{y:.4f}",
                        *("" if v is None else (f"{v:.6g}" if isinstance(v, float) else v) for v in vals), _wkt(m)])
    return path


def export(path: str | Path, items: list[Measurement], crs: str | None) -> Path:
    """Write measurements to a GeoPackage, CSV, GeoJSON or DXF file (by the suffix)."""
    from topolux.vector.write import write_dxf, write_geojson, write_gpkg

    path = Path(path)
    suffix = path.suffix.lower()
    items = list(items)
    if not items:
        raise ValueError("there are no measurements to export")
    if suffix == ".gpkg":
        return write_gpkg(path, _layers(items, crs))
    if suffix == ".csv":
        return write_csv(path, items)
    if suffix in (".geojson", ".json"):
        feats = [m.feature() for m in items]
        path.parent.mkdir(parents=True, exist_ok=True)
        return write_geojson(path, Layer(path.stem, feats, crs))
    if suffix == ".dxf":
        return write_dxf(path, _layers(items, crs), layer_of=lambda f: f"MEASURE_{f.props['kind'].upper()}")
    raise ValueError(f"{path.name}: use one of {', '.join(EXPORT_SUFFIXES)}")

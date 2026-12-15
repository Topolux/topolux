"""GeoJSON, KML/KMZ and DXF read; GeoJSON and DXF write."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from topolux.vector.model import Feature, Layer, close_ring

# --- GeoJSON ---------------------------------------------------------------


def _geojson_geom(g: dict, props: dict) -> list[Feature]:
    if not g:
        return []
    t, c = g.get("type"), g.get("coordinates")
    if t == "Point":
        return [Feature("Point", [[c]], dict(props))]
    if t == "LineString":
        return [Feature("LineString", [c], dict(props))]
    if t == "Polygon":
        return [Feature("Polygon", [close_ring(np.asarray(r, float)) for r in c], dict(props))] if c else []
    if t in ("MultiPoint", "MultiLineString", "MultiPolygon"):
        single = t[5:]
        return [f for part in c for f in _geojson_geom({"type": single, "coordinates": part}, props)]
    if t == "GeometryCollection":
        return [f for gg in g.get("geometries", []) for f in _geojson_geom(gg, props)]
    raise ValueError(f"unsupported GeoJSON geometry {t!r}")


def read_geojson(path: str | Path) -> list[Layer]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    crs = "EPSG:4326"
    name = (data.get("crs") or {}).get("properties", {}).get("name", "")
    m = re.search(r"EPSG:+(\d+)", name)
    if m and m.group(1) != "4326":
        crs = f"EPSG:{m.group(1)}"
    feats = data.get("features") if data.get("type") == "FeatureCollection" else \
        [data if data.get("type") == "Feature" else {"geometry": data}]
    layer = Layer(Path(path).stem, crs=crs)
    for f in feats:
        layer.features += _geojson_geom(f.get("geometry"), f.get("properties") or {})
    return [layer]


def write_geojson(path: str | Path, layer: Layer) -> Path:
    """GeoJSON is defined in WGS84 lon/lat; other systems are written with the legacy ``crs`` member."""
    def geom(f):
        if f.kind == "Point":
            return {"type": "Point", "coordinates": f.parts[0][0].tolist()}
        if f.kind == "LineString":
            return {"type": "LineString", "coordinates": f.parts[0].tolist()}
        return {"type": "Polygon", "coordinates": [np.vstack([r, r[:1]]).tolist() for r in f.parts]}

    out = {"type": "FeatureCollection", "name": layer.name,
           "features": [{"type": "Feature", "properties": f.props, "geometry": geom(f)} for f in layer.features]}
    if layer.crs and layer.crs.upper() != "EPSG:4326":
        out["crs"] = {"type": "name", "properties": {"name": layer.crs}}
    path = Path(path)
    path.write_text(json.dumps(out), encoding="utf-8")
    return path


# --- KML / KMZ -------------------------------------------------------------


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _kml_coords(text: str | None) -> np.ndarray:
    vals = [[float(v) for v in tup.split(",")] for tup in (text or "").split() if tup.strip()]
    if not vals:
        return np.zeros((0, 2))
    dim = min(len(v) for v in vals)
    return np.asarray([v[:dim] for v in vals], float)


def _kml_features(elem, props: dict) -> list[Feature]:
    out = []
    for child in elem:
        tag = _local(child.tag)
        if tag == "Point":
            c = _kml_coords(next((e.text for e in child.iter() if _local(e.tag) == "coordinates"), None))
            if len(c):
                out.append(Feature("Point", [c[:1]], dict(props)))
        elif tag == "LineString":
            c = _kml_coords(next((e.text for e in child.iter() if _local(e.tag) == "coordinates"), None))
            if len(c) >= 2:
                out.append(Feature("LineString", [c], dict(props)))
        elif tag == "Polygon":
            rings = []
            for part in child:
                if _local(part.tag) in ("outerBoundaryIs", "innerBoundaryIs"):
                    c = _kml_coords(next((e.text for e in part.iter() if _local(e.tag) == "coordinates"), None))
                    if len(c) >= 3:
                        rings.append((_local(part.tag) == "outerBoundaryIs", close_ring(c)))
            rings.sort(key=lambda r: not r[0])
            if rings and rings[0][0]:
                out.append(Feature("Polygon", [r for _, r in rings], dict(props)))
        elif tag == "MultiGeometry":
            out += _kml_features(child, props)
    return out


def read_kml(path: str | Path) -> list[Layer]:
    path = Path(path)
    if path.suffix.lower() == ".kmz":
        with zipfile.ZipFile(path) as z:
            name = next((n for n in z.namelist() if n.lower().endswith(".kml")), None)
            if name is None:
                raise ValueError(f"{path.name}: no KML document inside the KMZ")
            root = ElementTree.fromstring(z.read(name))
    else:
        root = ElementTree.parse(path).getroot()
    layer = Layer(path.stem, crs="EPSG:4326")  # KML is always WGS84 lon, lat, height
    for pm in root.iter():
        if _local(pm.tag) != "Placemark":
            continue
        props = {}
        for e in pm:
            if _local(e.tag) == "name" and e.text:
                props["name"] = e.text.strip()
        layer.features += _kml_features(pm, props)
    return [layer]


# --- DXF -------------------------------------------------------------------


def _ezdxf():
    import logging

    logging.getLogger("ezdxf").setLevel(logging.WARNING)  # it logs every header variable it skips
    try:
        import ezdxf
    except ImportError as exc:  # pragma: no cover - ezdxf is a dependency
        raise RuntimeError("DXF support needs ezdxf, which is installed with Topolux; reinstall Topolux") from exc
    return ezdxf


def read_dxf(path: str | Path) -> list[Layer]:
    """Points and polylines from the model space; closed polylines are polygons.

    A DXF file carries no coordinate system, so it is taken to be in the project's system.
    """
    doc = _ezdxf().readfile(str(path))
    layer = Layer(Path(path).stem, crs=None)
    for e in doc.modelspace():
        t = e.dxftype()
        props = {"layer": e.dxf.layer}
        if t == "POINT":
            layer.features.append(Feature("Point", [[list(e.dxf.location)]], props))
        elif t == "LWPOLYLINE":
            xy = np.asarray([p[:2] for p in e.get_points("xy")], float)
            elev = float(e.dxf.elevation) if e.dxf.hasattr("elevation") else 0.0
            pts = np.hstack([xy, np.full((len(xy), 1), elev)])
            layer.features += _poly_feature(pts, e.closed, props)
        elif t == "POLYLINE" and not (e.is_poly_face_mesh or e.is_polygon_mesh):
            pts = np.asarray([list(v.dxf.location) for v in e.vertices], float)
            layer.features += _poly_feature(pts, e.is_closed, props)
        elif t == "LINE":
            layer.features.append(Feature("LineString", [[list(e.dxf.start), list(e.dxf.end)]], props))
    return [layer]


def _nearest_aci(rgb) -> int:
    """The standard AutoCAD colour index nearest to ``rgb`` (1 to 255)."""
    from ezdxf.colors import DXF_DEFAULT_COLORS, int2rgb

    pal = np.array([int2rgb(c) for c in DXF_DEFAULT_COLORS[1:256]], float)
    return int(np.argmin(((pal - np.asarray(rgb, float)) ** 2).sum(1))) + 1


def _poly_feature(pts: np.ndarray, closed: bool, props: dict) -> list[Feature]:
    if len(pts) >= 3 and (closed or np.allclose(pts[0, :2], pts[-1, :2], rtol=0.0, atol=1e-9)):
        return [Feature("Polygon", [close_ring(pts)], props)]
    return [Feature("LineString", [pts], props)] if len(pts) >= 2 else []


def _hex_rgb(color: str) -> tuple[int, int, int]:
    c = color.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def write_dxf(path: str | Path, layers: list[Layer] | Layer, layer_of=None, colors: dict | None = None,
              color_of=None) -> Path:
    """Write features as DXF R2013 entities.

    ``layer_of(feature)`` names the DXF layer of a feature (default: the layer's name).
    ``colors`` maps DXF layer names to ``#rrggbb`` colours (true colour and the
    nearest of the 255 standard colours, for old programs); ``color_of(feature)``
    gives a feature its own colour.
    Lines at one height become LWPOLYLINEs with that elevation, others 3D polylines.
    """
    ezdxf = _ezdxf()
    from ezdxf import colors as dxf_colors

    layers = [layers] if isinstance(layers, Layer) else list(layers)
    doc = ezdxf.new("R2013")
    doc.units = 6  # metres
    msp = doc.modelspace()

    def add_layer(name):
        lay = doc.layers.add(name)
        col = (colors or {}).get(name)
        if col:
            rgb = _hex_rgb(col)
            lay.color = _nearest_aci(rgb)
            lay.rgb = rgb

    for layer in layers:
        if layer_of is None and layer.name not in doc.layers:  # kept even when empty
            add_layer(layer.name)
        for f in layer.features:
            name = layer_of(f) if layer_of else layer.name
            if name not in doc.layers:
                add_layer(name)
            attrs = {"layer": name}
            fc = color_of(f) if color_of else None
            if fc:
                attrs["true_color"] = dxf_colors.rgb2int(_hex_rgb(fc))
            if f.kind == "Point":
                p = f.parts[0][0]
                msp.add_point(tuple(p) if len(p) == 3 else (p[0], p[1], 0.0), dxfattribs=attrs)
                continue
            for part in f.parts:
                closed = f.kind == "Polygon"
                if part.shape[1] >= 3 and np.ptp(part[:, 2]) > 1e-9:
                    msp.add_polyline3d(part[:, :3].tolist(), close=closed, dxfattribs=attrs)
                else:
                    z = float(part[0, 2]) if part.shape[1] >= 3 else 0.0
                    msp.add_lwpolyline(part[:, :2].tolist(), format="xy", close=closed,
                                       dxfattribs={**attrs, "elevation": z})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(path)
    return path

"""Read any supported vector file."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from topolux.vector.formats import read_dxf, read_geojson, read_kml
from topolux.vector.gpkg import read_gpkg
from topolux.vector.model import Feature, Layer
from topolux.vector.shapefile import read_shapefile

READERS = {".gpkg": read_gpkg, ".geojson": read_geojson, ".json": read_geojson,
           ".kml": read_kml, ".kmz": read_kml, ".dxf": read_dxf, ".shp": read_shapefile}
SUFFIXES = tuple(READERS)


def read_vector(path: str | Path) -> list[Layer]:
    """Layers of a GeoPackage, GeoJSON, KML/KMZ, DXF or shapefile."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"vector file not found: {path}")
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        raise ValueError(f"{path.name}: unsupported vector format (use {', '.join(SUFFIXES)})")
    return reader(path)


def read_polygons(path: str | Path) -> tuple[list[Feature], str | None]:
    """Polygons of a vector file and their coordinate system (None = the project's).

    All polygon layers must share one system.
    """
    feats, crs = [], None
    for layer in read_vector(path):
        polys = [f for f in layer.features if f.kind == "Polygon"]
        if not polys:
            continue
        if feats and layer.crs != crs:
            raise ValueError(f"{Path(path).name}: polygon layers use different coordinate systems")
        feats += polys
        crs = layer.crs
    if not feats:
        raise ValueError(f"{Path(path).name}: no polygons found")
    return feats, crs


def to_stored(features: list[Feature], src_crs: str | None, frame) -> list[Feature]:
    """Features in the reconstruction's stored frame (project CRS minus its offset).

    ``src_crs`` None means the coordinates already are in the project CRS.
    Geographic systems hold (lon, lat); heights missing from the file stay missing.
    """
    from topolux.georef import crs as crs_mod

    dst = frame.crs
    off = np.asarray(frame.offset, float)
    geographic = src_crs is not None and crs_mod.is_geographic(src_crs)
    out = []
    for f in features:
        parts = []
        for p in f.parts:
            has_z = p.shape[1] >= 3
            if src_crs is not None and src_crs != dst:
                c = np.zeros((len(p), 3))
                if geographic:
                    c[:, 0], c[:, 1] = p[:, 1], p[:, 0]
                else:
                    c[:, :2] = p[:, :2]
                if has_z:
                    c[:, 2] = p[:, 2]
                c = crs_mod.transform(c, src_crs, dst)
            else:
                c = np.zeros((len(p), 3))
                c[:, : p.shape[1]] = p[:, :3]
            c = c - off
            parts.append(c if has_z else c[:, :2])
        out.append(Feature(f.kind, parts, dict(f.props)))
    return out

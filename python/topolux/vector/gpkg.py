"""GeoPackage (OGC 12-128r18) read and write with Python's own sqlite3.

Only what Topolux needs: vector feature tables with one geometry column.
QGIS, ArcGIS, GDAL and AutoCAD Map read the files directly.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from topolux.georef import crs as crs_mod
from topolux.vector.model import Layer
from topolux.vector.wkb import gpkg_blob, parse_gpkg_blob

_WGS84_WKT = ('GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,'
              'AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,'
              'AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],'
              'AUTHORITY["EPSG","4326"]]')
_GEOM_NAMES = {"Point": "POINT", "LineString": "LINESTRING", "Polygon": "POLYGON"}
_NAME_RE = re.compile(r"[^A-Za-z0-9_]")


def _table_name(name: str) -> str:
    name = _NAME_RE.sub("_", name) or "layer"
    return name if not name[0].isdigit() else "l_" + name


def _srs_row(crs: str | None) -> tuple:
    code = crs_mod.epsg_code(crs) if crs else None
    if code == 4326:
        return (4326, "WGS 84 geodetic", "EPSG", 4326, _WGS84_WKT, "longitude/latitude")
    if code:
        wkt = crs_mod.crs_wkt(crs) or "undefined"
        return (code, crs, "EPSG", code, wkt, "")
    # A local frame has no registered definition: GeoPackage's undefined Cartesian system.
    return (-1, "Undefined cartesian SRS", "NONE", -1, "undefined",
            "undefined cartesian coordinate reference system")


def write_gpkg(path: str | Path, layers: list[Layer] | Layer) -> Path:
    """Write layers to a new GeoPackage (an existing file is replaced)."""
    layers = [layers] if isinstance(layers, Layer) else list(layers)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    try:
        con.execute("PRAGMA application_id=1196444487")
        con.execute("PRAGMA user_version=10300")
        con.executescript("""
CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT NOT NULL, srs_id INTEGER PRIMARY KEY,
  organization TEXT NOT NULL, organization_coordsys_id INTEGER NOT NULL, definition TEXT NOT NULL,
  description TEXT);
CREATE TABLE gpkg_contents (table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL,
  identifier TEXT UNIQUE, description TEXT DEFAULT '',
  last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE, srs_id INTEGER,
  CONSTRAINT fk_gc_r_srs_id FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys(srs_id));
CREATE TABLE gpkg_geometry_columns (table_name TEXT NOT NULL, column_name TEXT NOT NULL,
  geometry_type_name TEXT NOT NULL, srs_id INTEGER NOT NULL, z TINYINT NOT NULL, m TINYINT NOT NULL,
  CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name),
  CONSTRAINT fk_gc_tn FOREIGN KEY (table_name) REFERENCES gpkg_contents(table_name),
  CONSTRAINT fk_gc_srs FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys (srs_id));
""")
        rows = [("Undefined cartesian SRS", -1, "NONE", -1, "undefined",
                 "undefined cartesian coordinate reference system"),
                ("Undefined geographic SRS", 0, "NONE", 0, "undefined",
                 "undefined geographic coordinate reference system"),
                ("WGS 84 geodetic", 4326, "EPSG", 4326, _WGS84_WKT,
                 "longitude/latitude coordinates in decimal degrees")]
        for layer in layers:
            srs = _srs_row(layer.crs)
            if srs[0] not in {r[1] for r in rows}:
                rows.append((srs[1], srs[0], srs[2], srs[3], srs[4], srs[5]))
        con.executemany("INSERT INTO gpkg_spatial_ref_sys VALUES (?,?,?,?,?,?)", rows)
        used = set()
        for layer in layers:
            _write_layer(con, layer, _srs_row(layer.crs)[0], used)
        con.commit()
    finally:
        con.close()
    return path


def _write_layer(con, layer: Layer, srs_id: int, used: set) -> None:
    table = _table_name(layer.name)
    while table in used:
        table += "_"
    used.add(table)
    kinds = {f.kind for f in layer.features}
    geom_type = _GEOM_NAMES[kinds.pop()] if len(kinds) == 1 else "GEOMETRY"
    z = bool(layer.features) and all(f.has_z for f in layer.features)
    fields = dict(layer.fields)
    for f in layer.features:
        for k, v in f.props.items():
            if k not in fields:
                fields[k] = "INTEGER" if isinstance(v, (bool, int)) else "REAL" if isinstance(v, float) else "TEXT"
    fid = next((k for k in fields if k.lower() == "fid"), None)  # a feature id becomes the table's key
    if fid is not None:
        ids = [f.props.get(fid) for f in layer.features]
        if any(not isinstance(i, int) for i in ids) or len(set(ids)) != len(ids):
            fid = None
        fields = {k: t for k, t in fields.items() if k.lower() != "fid"}
    cols = [_table_name(k) for k in fields]
    defs = "".join(f', "{c}" {t}' for c, t in zip(cols, fields.values(), strict=True))
    con.execute(f'CREATE TABLE "{table}" (fid INTEGER PRIMARY KEY AUTOINCREMENT, geom {geom_type}{defs})')
    head = ["fid"] if fid is not None else []
    marks = ",".join("?" * (len(cols) + 1 + len(head)))
    names = ",".join(f'"{c}"' for c in [*head, "geom", *cols])
    con.executemany(f'INSERT INTO "{table}" ({names}) VALUES ({marks})',
                    ([*([f.props[fid]] if fid is not None else []), gpkg_blob(f, srs_id, z),
                      *(f.props.get(k) for k in fields)] for f in layer.features))
    if layer.features:
        b = [f.bounds() for f in layer.features]
        ext = (min(v[0] for v in b), min(v[1] for v in b), max(v[2] for v in b), max(v[3] for v in b))
    else:
        ext = (None,) * 4
    con.execute("INSERT INTO gpkg_contents (table_name, data_type, identifier, min_x, min_y, max_x, max_y, srs_id)"
                " VALUES (?, 'features', ?, ?, ?, ?, ?, ?)", (table, layer.name, *ext, srs_id))
    con.execute("INSERT INTO gpkg_geometry_columns VALUES (?, 'geom', ?, ?, ?, 0)", (table, geom_type, srs_id, int(z)))


def read_gpkg(path: str | Path) -> list[Layer]:
    """All feature layers of a GeoPackage."""
    con = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)
    try:
        cols = con.execute("SELECT g.table_name, g.column_name, g.srs_id, s.organization, s.organization_coordsys_id,"
                           " s.definition FROM gpkg_geometry_columns g LEFT JOIN gpkg_spatial_ref_sys s"
                           " ON g.srs_id = s.srs_id").fetchall()
        layers = []
        for table, geom_col, srs_id, org, org_id, definition in cols:
            crs = None
            if org and org.upper() == "EPSG" and org_id and org_id > 0:
                crs = f"EPSG:{org_id}"
            elif definition and definition != "undefined" and srs_id not in (-1, 0):
                crs = definition
            cur = con.execute(f'SELECT * FROM "{table}"')
            names = [d[0] for d in cur.description]
            gi = names.index(geom_col)
            layer = Layer(table, crs=crs)
            for row in cur:
                props = {n: v for i, n in enumerate(names) if i != gi and n != "fid" for v in [row[i]]}
                layer.features += parse_gpkg_blob(row[gi], props)
            layers.append(layer)
        return layers
    finally:
        con.close()

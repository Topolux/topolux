"""``topolux vector``: point, line and polygon layers of the project; index statistics and application maps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from topolux.cli.measure import _coord, _value


def _field(text: str) -> tuple[str, str]:
    name, _, ftype = text.partition(":")
    ftype = {"": "TEXT", "text": "TEXT", "str": "TEXT", "int": "INTEGER", "integer": "INTEGER", "real": "REAL",
             "float": "REAL", "number": "REAL"}.get(ftype.lower())
    if not name or ftype is None:
        raise argparse.ArgumentTypeError(f"{text!r} is not name or name:text|integer|real")
    return name, ftype


def _attr(text: str) -> tuple[str, str]:
    k, sep, v = text.partition("=")
    if not sep or not k:
        raise argparse.ArgumentTypeError(f"{text!r} is not name=value")
    return k, v


def _guess(v: str):
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return v


def _floats(text: str) -> list[float]:
    try:
        return [float(t) for t in text.replace(";", ",").split(",") if t.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a list of numbers like 120,100,80") from None


def print_stats(rows: list[dict], raster: str, out=None) -> None:
    key = "id" if rows and "id" in rows[0] else "name"
    print(f"{key:>10s} {'cells':>8s} {'mean':>10s} {'std':>10s} {'min':>10s} {'max':>10s} {'median':>10s}"
          f"   ({raster})", file=out)
    for r in rows:
        print(f"{str(r[key]):>10s} {r['count']:8d} " + " ".join(f"{_value(r.get(k)):>10s}"
              for k in ("mean", "std", "min", "max", "median")), file=out)


def cmd_vector(a) -> int:
    from topolux.api import Project
    from topolux.cli import _config_path

    project = Project(_config_path(a.config))
    w = a.what
    if w == "layers":
        store = project.vectors()
        if not len(store):
            print("no layers yet (topolux vector new or topolux vector import)")
        for ly in store:
            fields = ", ".join(f"{k}:{t.lower()}" for k, t in ly.fields.items()) or "no fields"
            print(f"{ly.name}  ({ly.geometry}, {len(ly.features)} features, {ly.color}; {fields})")
            if a.features:
                for f in ly.features:
                    props = ", ".join(f"{k}={_value(f.props.get(k))}" for k in ly.fields)
                    xy = f.coords[0]
                    print(f"  {f.id:4d}  {len(f.coords)} vertices from {xy[0]:.3f}, {xy[1]:.3f}  {props}")
        return 0
    store = project.vectors()
    if w == "new":
        lay = store.add_layer(a.name, a.geometry, a.color, dict(a.field or []))
        print(f"added layer {lay.name} ({lay.geometry})")
    elif w == "add":
        props = {k: _guess(v) for k, v in (a.attr or [])}
        lay = store.layer(a.layer)
        shapes = [[c] for c in a.coords] if lay.geometry == "Point" else [a.coords]
        for c in shapes:
            f = project.add_vector(lay.name, c[0] if lay.geometry == "Point" else c, props, height=a.height,
                                   step=a.step)
            print(f"added feature {f.id} to {lay.name}")
    elif w == "import":
        for n in project.import_vectors(Path(a.file).resolve(), a.name):
            print(f"imported layer {n} ({len(project.vectors().layer(n).features)} features)")
    elif w == "export":
        out = project.export_vectors(Path(a.out).resolve(), a.layers.split(",") if a.layers else None)
        for p in out if isinstance(out, list) else [out]:
            print(f"wrote {p}")
    elif w == "delete":
        if a.ids:
            for i in a.ids:
                store.remove_feature(a.layer, i)
            print(f"deleted {len(a.ids)} features")
        else:
            store.remove_layer(a.layer)
            print(f"deleted layer {a.layer}")
    elif w == "stats":
        rows = project.vector_stats(a.layer, a.index, band=a.band, save=a.save)
        print_stats(rows, a.index)
        if a.save:
            print("saved as fields of the layer")
        if a.json:
            Path(a.json).write_text(json.dumps(rows, indent=1))
    elif w == "rx":
        r = project.prescription_map(a.fields, a.index, cell=a.cell, zones=a.zones, method=a.method, rates=a.rates,
                                     band=a.band, out=Path(a.out).resolve() if a.out else None, layer=a.layer)
        print(f"{len(r['features'])} squares of {a.cell:g} m; zone limits ({a.index}): "
              + (", ".join(f"{b:.4f}" for b in r["breaks"]) or "-"))
        for z in r["zones"]:
            line = f"  zone {z['zone']}: {z['squares']:5d} squares {z['area_m2'] / 10000:8.2f} ha" \
                   f"  mean {_value(z['index_mean'])}"
            if z["rate"] is not None:
                line += f"  rate {_value(z['rate'])}  total {_value(z['amount'])}"
            print(line)
        if r.get("path"):
            print(f"wrote {r['path']}")
        if r.get("layer"):
            print(f"added layer {r['layer']}")
    return 0


def add_parser(sub) -> None:
    s = sub.add_parser("vector", help="vector layers: points, lines and polygons; import, export, index "
                                      "statistics per polygon and application maps",
                       description="Layers are kept with the project in its coordinate system. Vertices are x,y "
                                   "or x,y,z (put -- before negative values).")
    vs = s.add_subparsers(dest="what", required=True)

    def cfg(p):
        p.add_argument("-c", "--config", default=".", help="project file or folder (default: .)")
        p.set_defaults(func=cmd_vector)
        return p

    p = cfg(vs.add_parser("layers", help="list the layers"))
    p.add_argument("--features", action="store_true", help="also list every feature and its attributes")
    p = cfg(vs.add_parser("new", help="add an empty layer"))
    p.add_argument("name")
    p.add_argument("-g", "--geometry", required=True, choices=["point", "line", "polygon"])
    p.add_argument("--color", help="colour as #rrggbb")
    p.add_argument("--field", action="append", type=_field, help="attribute field name or name:text|integer|real "
                                                                 "(repeat for more)")
    p = cfg(vs.add_parser("add", help="add a point, line or polygon to a layer"))
    p.add_argument("layer")
    p.add_argument("coords", nargs="+", type=_coord, help="vertices: x,y or x,y,z (several points: one each)")
    p.add_argument("--attr", action="append", type=_attr, help="attribute name=value (repeat for more)")
    p.add_argument("--height", choices=["dsm", "dtm"], help="take the heights from the DSM or DTM")
    p.add_argument("--step", type=float, help="with --height: add a vertex every STEP m so lines follow the ground")
    p = cfg(vs.add_parser("import", help="add the features of a GeoPackage, GeoJSON, KML/KMZ, DXF or shapefile"))
    p.add_argument("file")
    p.add_argument("--name", help="layer name (default: the file's layer names)")
    p = cfg(vs.add_parser("export", help="write layers to .gpkg, .dxf, .geojson or .shp"))
    p.add_argument("out", help="output file; GeoJSON and shapefile write one file per layer")
    p.add_argument("--layers", help="only these layers, e.g. Parcels,Roads")
    p = cfg(vs.add_parser("delete", help="delete features of a layer, or the whole layer"))
    p.add_argument("layer")
    p.add_argument("ids", nargs="*", type=int, help="feature numbers (none: the whole layer)")

    def index_args(p):
        p.add_argument("--index", default="ndvi", help="index map (ndvi, ndre, gndvi ..., reflectance, temperature, "
                                                       "dsm, dtm) or a GeoTIFF (default ndvi)")
        p.add_argument("--band", type=int, default=1, help="band of a multi-band raster (default 1)")

    p = cfg(vs.add_parser("stats", help="index statistics inside each polygon of a layer or vector file"))
    p.add_argument("layer", help="polygon layer of the project, or a vector file")
    index_args(p)
    p.add_argument("--save", action="store_true", help="keep mean, min, max and std as fields of the layer")
    p.add_argument("--json", help="also write the statistics to this JSON file")
    p = cfg(vs.add_parser("rx", help="grid application (prescription) map over field polygons from an index map"))
    p.add_argument("fields", help="polygon layer of the project, or a vector file with the field boundaries")
    index_args(p)
    p.add_argument("--cell", type=float, default=10.0, help="grid cell size in m (default 10)")
    p.add_argument("--zones", type=int, default=3, help="number of zones (default 3)")
    p.add_argument("--method", choices=["quantile", "equal"], default="quantile",
                   help="quantile: equal numbers of cells per zone; equal: equal index ranges (default quantile)")
    p.add_argument("--rates", type=_floats, help="rate per zone, lowest index zone first, e.g. 120,100,80 (kg/ha)")
    p.add_argument("--out", help="write the map to .shp, .gpkg, .geojson or .dxf")
    p.add_argument("--layer", help="also keep the map as a project layer with this name")

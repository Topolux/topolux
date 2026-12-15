"""``topolux measure``: coordinates, distances, areas, profiles, cross-sections and volumes on the DSM and DTM."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

GEOM_OF = {"point": "Point", "distance": "LineString", "profile": "LineString", "sections": "LineString",
           "area": "Polygon", "volume": "Polygon"}
LABELS = {
    "x": ("X", "m"), "y": ("Y", "m"), "z": ("Z", "m"), "z_dsm": ("DSM height", "m"), "z_dtm": ("DTM height", "m"),
    "length_2d_m": ("horizontal length", "m"), "length_3d_m": ("3D length", "m"),
    "surface_length_m": ("along the surface", "m"), "void_length_m": ("without data", "m"),
    "z_start": ("start height", "m"), "z_end": ("end height", "m"), "dz_m": ("height difference", "m"),
    "slope_pct": ("slope", "%"), "segments": ("segments", ""), "area_2d_m2": ("horizontal area", "m2"),
    "area_3d_m2": ("3D area", "m2"), "surface_area_m2": ("surface area", "m2"), "perimeter_m": ("perimeter", "m"),
    "z_min": ("lowest", "m"), "z_max": ("highest", "m"), "z_mean": ("mean height", "m"),
    "void_area_m2": ("without data", "m2"), "length_m": ("length", "m"), "step_m": ("sample step", "m"),
    "interval_m": ("interval", "m"), "width_m": ("width", "m"), "volume_between_m3": ("volume between", "m3"),
    "cut_m3": ("cut", "m3"), "fill_m3": ("fill", "m3"), "net_m3": ("net", "m3"),
    "uncertainty_m3": ("uncertainty (+/-)", "m3"), "area_m2": ("area", "m2"), "base": ("base", ""),
    "base_height_m": ("base height", "m"), "cells": ("cells", ""), "cell_m": ("cell size", "m"),
    "climb_m": ("climb", "m"), "descent_m": ("descent", "m"),
}


def _coord(text: str) -> list[float]:
    try:
        v = [float(t) for t in text.replace(";", ",").split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not x,y or x,y,z") from None
    if len(v) not in (2, 3):
        raise argparse.ArgumentTypeError(f"{text!r} is not x,y or x,y,z")
    return v


def _shapes(project, kind: str, a) -> list[tuple[str, list]]:
    """(name, vertices) of each shape to measure: the coordinates given, or every matching feature of a file."""
    if a.file:
        from topolux.vector.read import read_vector, to_stored

        _, frame = project._frame()
        geom = GEOM_OF[kind]
        out = []
        for layer in read_vector(Path(a.file).resolve()):
            feats = [f for f in layer.features if f.kind == geom]
            for i, f in enumerate(to_stored(feats, layer.crs, frame), 1):
                name = f.props.get("name") or f.props.get("Name") or f"{layer.name} {i}"
                out.append((str(name), f.parts[0] if geom != "Point" else f.parts[0][:1]))
        if not out:
            raise ValueError(f"{Path(a.file).name}: no {geom} features for a {kind}")
        return out
    if not a.coords:
        raise ValueError("give the vertices as x,y (or x,y,z) or a vector file with --file")
    if kind == "point":
        return [("", [c]) for c in a.coords]
    return [("", a.coords)]


def _value(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:,.3f}".replace(",", " ")
    return str(v)


def print_result(name: str, kind: str, result: dict, out=sys.stdout) -> None:
    print(name or kind, file=out)
    for k, v in result.items():
        if isinstance(v, (dict, list)):
            continue
        lab, unit = LABELS.get(k, (k, ""))
        if k not in LABELS and k.rsplit("_", 1)[-1] in ("dsm", "dtm"):  # profile figures per surface
            base, surf = k.rsplit("_", 1)
            lab, unit = LABELS.get(base, (base, ""))
            lab = f"{surf.upper()} {lab}"
        print(f"  {lab:20s} {_value(v):>16s} {unit}".rstrip(), file=out)


def cmd_measure(a) -> int:
    from topolux.api import Project
    from topolux.cli import _config_path

    project = Project(_config_path(a.config))
    if a.what == "list":
        store = project.measurements()
        if not len(store):
            print("no saved measurements")
        for m in store:
            print_result(f"{m.id:3d}  {m.name} ({m.kind}, {m.created})", m.kind, m.result)
        return 0
    if a.what == "export":
        ids = [int(i) for i in a.ids.split(",")] if a.ids else None
        out = project.export_measurements(Path(a.out).resolve(), ids)
        print(f"wrote {out}")
        return 0
    if a.what == "delete":
        store = project.measurements()
        for i in a.ids:
            store.remove(i)
        print(f"deleted {len(a.ids)}")
        return 0
    kind = a.what
    opts = {}
    if kind in ("distance", "profile", "sections") and a.step is not None:
        opts["step"] = a.step
    if kind == "sections":
        opts.update(interval=a.interval, width=a.width)
    if kind == "volume":
        base = a.base
        if base is None:
            base = "fixed" if a.base_z is not None else ("surface" if a.base_surface else "triangulated")
        opts.update(base=base, base_z=a.base_z, base_surface=a.base_surface, use_polygon_z=a.polygon_z)
    rows = []
    shapes = _shapes(project, kind, a)
    for i, (name, coords) in enumerate(shapes, 1):
        m = project.measure(kind, coords, surface=getattr(a, "surface", "dsm"), name=a.name or name,
                            save=a.save, source="cli", **opts)
        title = m.name or (f"{kind} {i}" if len(shapes) > 1 else kind)
        print_result(title + (f"  (saved as {m.id})" if a.save else ""), kind, m.result)
        rows.append({"name": title, "kind": kind, "result": m.result})
        stem = f"_{i}" if len(shapes) > 1 else ""
        if kind == "profile" and a.csv:
            from topolux.measure import write_profile_csv

            p = Path(a.csv)
            print(f"  wrote {write_profile_csv(p.with_name(p.stem + stem + p.suffix), m.details)}")
        if kind == "sections":
            from topolux.measure import write_sections_csv, write_sections_dxf

            if a.csv:
                p = Path(a.csv)
                print(f"  wrote {write_sections_csv(p.with_name(p.stem + stem + p.suffix), m.details)}")
            if a.dxf:
                p = Path(a.dxf)
                out = write_sections_dxf(p.with_name(p.stem + stem + p.suffix), m.details, sheet=not a.no_sheet,
                                         exaggeration=a.exaggeration)
                print(f"  wrote {out}" + ("" if a.no_sheet else f" and {out.with_name(out.stem + '_sheet.dxf')}"))
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    return 0


def add_parser(sub) -> None:
    s = sub.add_parser("measure", help="measure on the DSM and DTM: point, distance, area, profile, "
                                       "cross-sections, volume; list, export or delete saved measurements",
                       description="Vertices are x,y or x,y,z in the project's coordinate system "
                                   "(put -- before negative values), or every matching shape of a vector file "
                                   "(--file). --save keeps the result with the project.")
    ms = s.add_subparsers(dest="what", required=True)

    def common(p, surface=True):
        p.add_argument("coords", nargs="*", type=_coord, help="vertices: x,y or x,y,z")
        p.add_argument("-c", "--config", default=".", help="project file or folder (default: .)")
        p.add_argument("--file", help="take the shapes from a GeoPackage, GeoJSON, KML/KMZ or DXF file")
        if surface:
            p.add_argument("--surface", default="dsm", choices=["dsm", "dtm"], help="height model (default dsm)")
        p.add_argument("--name", help="name of the measurement")
        p.add_argument("--save", action="store_true", help="keep the measurement with the project")
        p.add_argument("--json", help="also write the results to this JSON file")
        p.set_defaults(func=cmd_measure)

    common(ms.add_parser("point", help="coordinates and DSM/DTM heights of points"), surface=False)
    p = ms.add_parser("distance", help="horizontal, 3D and along-surface length of a line")
    common(p)
    p.add_argument("--step", type=float, help="sample step along the surface in m (default: the cell size)")
    common(ms.add_parser("area", help="horizontal and surface area of a polygon"))
    p = ms.add_parser("profile", help="DSM and DTM heights along a line")
    common(p, surface=False)
    p.add_argument("--step", type=float, help="sample step in m (default: the cell size)")
    p.add_argument("--csv", help="write chainage, x, y and heights to this CSV file")
    p = ms.add_parser("sections", help="cross-sections at a fixed interval along an axis")
    common(p, surface=False)
    p.add_argument("--interval", type=float, default=10.0, help="distance between sections in m (default 10)")
    p.add_argument("--width", type=float, default=20.0, help="section width in m, centred on the axis (default 20)")
    p.add_argument("--step", type=float, help="sample step across in m (default: the cell size)")
    p.add_argument("--dxf", help="write the sections to this DXF file (plus <name>_sheet.dxf drawn flat)")
    p.add_argument("--no-sheet", action="store_true", help="leave out the flat drawing")
    p.add_argument("--exaggeration", type=float, default=1.0, help="vertical exaggeration of the flat drawing")
    p.add_argument("--csv", help="write every section sample to this CSV file")
    p = ms.add_parser("volume", help="cut and fill inside a polygon (see also topolux volume)")
    common(p)
    p.add_argument("--base", choices=["triangulated", "lowest", "mean", "fixed", "surface"],
                   help="base (default: surface through the corners)")
    p.add_argument("--base-z", type=float, help="height of the base plane (base fixed)")
    p.add_argument("--base-surface", help="dsm, dtm or a height GeoTIFF (base surface)")
    p.add_argument("--polygon-z", action="store_true", help="take the base heights from the vertices")
    p = ms.add_parser("list", help="show the saved measurements")
    p.add_argument("-c", "--config", default=".")
    p.set_defaults(func=cmd_measure)
    p = ms.add_parser("export", help="write saved measurements to GeoPackage, CSV, GeoJSON or DXF")
    p.add_argument("out", help="output file: .gpkg, .csv, .geojson or .dxf")
    p.add_argument("-c", "--config", default=".")
    p.add_argument("--ids", help="only these measurements, e.g. 1,3,4")
    p.set_defaults(func=cmd_measure)
    p = ms.add_parser("delete", help="delete saved measurements")
    p.add_argument("ids", nargs="+", type=int)
    p.add_argument("-c", "--config", default=".")
    p.set_defaults(func=cmd_measure)

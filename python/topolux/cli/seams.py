"""``topolux seams``: which photo each part of the orthomosaic comes from, and areas given to a chosen photo."""

from __future__ import annotations

import argparse
from pathlib import Path


def _xy(text: str) -> tuple[float, float]:
    try:
        v = [float(t) for t in text.replace(";", ",").split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not x,y") from None
    if len(v) not in (2, 3):
        raise argparse.ArgumentTypeError(f"{text!r} is not x,y")
    return v[0], v[1]


def _project(a):
    from topolux.api import Project
    from topolux.cli import _config_path

    return Project(_config_path(a.config))


def _polygons(prj, a) -> list[list[tuple[float, float]]]:
    if a.file:
        from topolux.vector.read import read_vector, to_stored

        _, frame = prj._frame()
        out = []
        for layer in read_vector(Path(a.file).resolve()):
            for f in to_stored([f for f in layer.features if f.kind == "Polygon"], layer.crs, frame):
                out.append([tuple(map(float, p[:2])) for p in f.parts[0]])
        if not out:
            raise ValueError(f"{Path(a.file).name}: no polygons")
        return out
    if not a.polygon or len(a.polygon) < 3:
        raise ValueError("give three or more corners as x,y with --polygon, or a vector file with --file")
    return [list(a.polygon)]


def _print_edits(edits) -> None:
    if not edits:
        print("no source edits: every area takes the photo that sees it best")
        return
    for k, e in enumerate(edits, 1):
        x0, y0, x1, y1 = e.bounds()
        print(f"{k:3d}  {e.photo:<32s} {e.area():12.1f} m2   {x0:.2f},{y0:.2f} .. {x1:.2f},{y1:.2f}")


def cmd_seams(a) -> int:
    prj = _project(a)
    if a.what == "list":
        _print_edits(prj.source_edits())
        return 0
    if a.what == "add":
        edits = prj.source_edits()
        for poly in _polygons(prj, a):
            edits = prj.add_source_edit(a.photo, poly)
        _print_edits(edits)
        print("run 'topolux seams apply' (or the project) to update the orthomosaic")
        return 0
    if a.what == "remove":
        edits = prj.remove_source_edit(a.number - 1)
        _print_edits(edits)
        return 0
    if a.what == "clear":
        prj.clear_source_edits()
        print("source edits removed")
        return 0
    if a.what == "photos":
        now = prj.source_photo_at(a.x, a.y)
        got = prj.photos_at(a.x, a.y, a.z, limit=a.limit)
        if now:
            print(f"the orthomosaic takes {now} here")
        if not got:
            print("no photo sees this point")
            return 1
        for c in got:
            mark = "*" if c.name == now else " "
            print(f"{mark} {c.name:<32s} {c.score:6.3f}   pixel {c.uv[0]:.0f},{c.uv[1]:.0f}")
        return 0
    if a.what == "apply":
        ctx = prj.run(until="ortho")
        m = ctx.metrics.get("ortho", {})
        if not m:
            print("the orthomosaic is up to date")
            return 0
        how = "tiles rebuilt" if m.get("incremental") else "tiles (whole orthomosaic)"
        print(f"orthomosaic {ctx.artifacts['ortho']}: {m.get('tiles_rebuilt', 0)} {how}, "
              f"{m.get('edited_areas', 0)} edited areas")
        return 0
    return 2


def add_parser(sub) -> None:
    s = sub.add_parser("seams", help="seamlines of the orthomosaic: which photo each area comes from, and areas "
                                     "given to a chosen photo",
                       description="Coordinates are x,y in the project's coordinate system. The edits are kept in "
                                   "the project ([ortho] edits); the next run rebuilds only the orthomosaic tiles "
                                   "they change.")
    ds = s.add_subparsers(dest="what", required=True)

    def cfg(p):
        p.add_argument("-c", "--config", default=".", help="project file or folder (default: .)")
        p.set_defaults(func=cmd_seams)
        return p

    cfg(ds.add_parser("list", help="the source edits, in order (a later one wins where two overlap)"))
    p = cfg(ds.add_parser("add", help="take the area inside a polygon from PHOTO"))
    p.add_argument("photo", help="name of an aligned photo, e.g. IMG_0042.JPG")
    p.add_argument("--polygon", nargs="+", type=_xy, metavar="X,Y", help="corners of the area")
    p.add_argument("--file", help="vector file whose polygons all go to PHOTO (GeoJSON, GeoPackage, DXF, KML, SHP)")
    p = cfg(ds.add_parser("remove", help="remove edit number N (as 'list' shows it)"))
    p.add_argument("number", type=int)
    cfg(ds.add_parser("clear", help="remove every source edit"))
    p = cfg(ds.add_parser("photos", help="photos that see a point, best first, and the one the orthomosaic takes"))
    p.add_argument("x", type=float)
    p.add_argument("y", type=float)
    p.add_argument("--z", type=float, help="height (default: from the DSM)")
    p.add_argument("--limit", type=int, default=10)
    cfg(ds.add_parser("apply", help="update the orthomosaic (and anything before it that is out of date)"))

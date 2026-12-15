"""``topolux draw``: 3D drawing on the textured mesh and the oblique photos (cadastre layers, building tools)."""

from __future__ import annotations

import argparse
import json

import numpy as np

from topolux.cli.measure import _coord
from topolux.cli.vector import _attr, _guess


def _px(text: str) -> tuple[str, float, float]:
    name, sep, uv = text.rpartition(":")
    try:
        u, v = (float(t) for t in uv.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not PHOTO:u,v") from None
    if not sep or not name:
        raise argparse.ArgumentTypeError(f"{text!r} is not PHOTO:u,v")
    return name, u, v


def _region(a):
    if not getattr(a, "region", None):
        return None
    if a.region == "boundary":
        return "boundary"
    try:
        r = [float(t) for t in a.region.split(",")]
    except ValueError:
        r = []
    if len(r) != 4:
        raise SystemExit("--region is 'boundary' or xmin,ymin,xmax,ymax")
    return tuple(r)


def _xyz(p) -> str:
    return f"{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}"


def cmd_draw(a) -> int:
    from topolux.api import Project
    from topolux.cli import _config_path

    project = Project(_config_path(a.config))
    w = a.what
    if w == "template":
        added = project.add_cadastre_layers(a.lang)
        print("added layers: " + ", ".join(added) if added else "the cadastre layers are already there")
        return 0
    if w == "pick":
        pick = project.pick(a.photo, a.u, a.v, snap_px=a.snap_px, region=_region(a))
        if pick is None:
            print("the click does not meet the mesh")
            return 1
        print(f"{_xyz(pick.point)}  ({pick.kind}, {pick.distance:.1f} m from the camera)")
        if a.json:
            print(json.dumps(pick.to_dict()))
        return 0
    if w == "views":
        views = project.views(a.xyz, hidden=a.all, region=_region(a))
        if not views:
            print("no photo sees this point")
            return 1
        for v in views[:a.top]:
            state = "" if v.visible else "  hidden"
            print(f"{v.name:40s} {v.u:9.1f} {v.v:9.1f}  {v.distance:7.1f} m  {v.angle:5.1f} deg{state}")
        return 0
    if w == "render":
        from PIL import Image

        from topolux.draw3d import Viewpoint, render_view

        index = project.mesh_index(_region(a))
        vp = Viewpoint.fit(index, yaw=a.yaw, pitch=a.pitch)
        rgb, _, _ = render_view(index, vp, a.width, a.height)
        Image.fromarray(rgb).save(a.out)
        print(f"wrote {a.out} ({index.n_faces} faces)")
        return 0
    props = {k: _guess(v) for k, v in (a.attr or [])}
    if w == "rect":
        from topolux.draw3d import tools

        if (a.width is None) == (a.through is None):
            raise SystemExit("give --width or --through")
        ring = tools.rectangle(a.p1, a.p2, a.width) if a.width is not None else \
            tools.rectangle_through(a.p1, a.p2, a.through)
        f = project.draw(a.layer, ring, props, height=a.height)
    else:  # add
        pts = [np.asarray(c, np.float64) for c in a.xyz or []]
        rays = project.photo_rays() if a.px else None
        for name, u, v in a.px or []:
            pick = rays.pick(name, u, v, snap_px=a.snap_px, drawings=project.drawings())
            if pick is None:
                raise SystemExit(f"{name}:{u:g},{v:g} does not meet the mesh")
            print(f"  {name}:{u:g},{v:g} -> {_xyz(pick.point)} ({pick.kind})")
            pts.append(pick.point)
        if not pts:
            raise SystemExit("give vertices with --xyz or --px")
        if any(len(p) < 3 for p in pts):
            raise SystemExit("3D drawing needs x,y,z vertices")
        f = project.draw(a.layer, np.array(pts), props, square=a.square, snap=a.snap, share=a.share,
                         height=a.height)
    print(f"added feature {f.id} to {a.layer}: " + "; ".join(_xyz(p) for p in f.parts[0]))
    return 0


def add_parser(sub) -> None:
    s = sub.add_parser("draw", help="3D drawing on the textured mesh and the oblique photos: cadastre layers, "
                                    "picks in photos, building tools",
                       description="Coordinates are x,y,z in the project's coordinate system; photo clicks are "
                                   "PHOTO:u,v in pixels (from the top left). The drawings go to the vector layers "
                                   "(topolux vector).")
    ds = s.add_subparsers(dest="what", required=True)

    def cfg(p, region=True):
        p.add_argument("-c", "--config", default=".", help="project file or folder (default: .)")
        if region:
            p.add_argument("--region", help="open part of the mesh: 'boundary' or xmin,ymin,xmax,ymax")
        p.set_defaults(func=cmd_draw)
        return p

    p = cfg(ds.add_parser("template", help="add the cadastre layers (buildings, parcels, walls, fences, roads, "
                                           "points)"), region=False)
    p.add_argument("--lang", choices=["en", "tr"], default="en", help="layer and field names (tr: BINA, PARSEL ...)")
    p = cfg(ds.add_parser("pick", help="the 3D point at a pixel of a photo"))
    p.add_argument("photo")
    p.add_argument("u", type=float)
    p.add_argument("v", type=float)
    p.add_argument("--snap-px", type=float, default=8.0, help="snap to a corner or edge within this many pixels "
                                                               "(0: off; default 8)")
    p.add_argument("--json", action="store_true", help="also print the result as JSON")
    p = cfg(ds.add_parser("views", help="the photos that see a 3D point, best first, with its pixel in each"))
    p.add_argument("xyz", type=_coord)
    p.add_argument("--all", action="store_true", help="also list photos where the point is hidden")
    p.add_argument("--top", type=int, default=10, help="how many to list (default 10)")
    p = cfg(ds.add_parser("render", help="picture of the mesh (check what is there)"))
    p.add_argument("out", help="PNG or JPEG file")
    p.add_argument("--yaw", type=float, default=0.0, help="view direction, degrees clockwise from north")
    p.add_argument("--pitch", type=float, default=45.0, help="degrees below the horizon (90: from above)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=960)

    def feature_args(p):
        p.add_argument("--attr", action="append", type=_attr, help="attribute name=value (repeat for more)")
        p.add_argument("--height", choices=["dsm", "dtm"], help="take the heights from the DSM or DTM "
                                                                "(dtm: building footprint on the ground)")

    p = cfg(ds.add_parser("add", help="add a 3D point, line or polygon from coordinates or photo clicks"),
            region=False)
    p.add_argument("layer")
    p.add_argument("--xyz", action="append", type=_coord, help="vertex x,y,z (repeat; comes before --px vertices)")
    p.add_argument("--px", action="append", type=_px, help="vertex as a photo click PHOTO:u,v (repeat)")
    p.add_argument("--snap-px", type=float, default=8.0, help="with --px: snap within this many pixels (default 8)")
    p.add_argument("--snap", type=float, default=0.0, help="move each vertex to a drawn vertex, mesh corner or edge "
                                                           "within this many metres")
    p.add_argument("--square", action="store_true", help="polygon: make the corners right angles")
    p.add_argument("--share", type=float, default=0.0, help="polygon: take the corners of neighbouring polygons "
                                                            "within this many metres (shared walls)")
    feature_args(p)
    p = cfg(ds.add_parser("rect", help="add a rectangle from one edge and its width or a point on the other side"),
            region=False)
    p.add_argument("layer")
    p.add_argument("p1", type=_coord)
    p.add_argument("p2", type=_coord)
    p.add_argument("--width", type=float, help="width in m, to the left of p1-p2 (negative: to the right)")
    p.add_argument("--through", type=_coord, help="a point on the opposite edge")
    feature_args(p)


__all__ = ["add_parser", "cmd_draw"]

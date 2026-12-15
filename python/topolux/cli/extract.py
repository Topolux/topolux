"""``topolux extract``: semi-automatic building extraction (candidates the operator accepts or rejects)."""

from __future__ import annotations

import json


def _ids(text: str) -> list[int]:
    out = []
    for part in str(text).replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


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


def cmd_extract(a) -> int:
    from topolux.api import Project
    from topolux.cli import _config_path

    project = Project(_config_path(a.config))
    w = a.what
    if w == "buildings":
        new = project.extract_buildings(_region(a), min_height=a.min_height, min_area=a.min_area,
                                        walls=not a.no_walls, res=a.res)
        print(f"{len(new)} new building candidates")
        for c in new:
            print("  " + c.summary())
            for note in c.props.get("notes", [])[1:]:
                print(f"        {note}")
        print("accept with 'topolux extract accept IDS' or '--min-score', reject with 'topolux extract reject IDS'")
        return 0
    cands = project.building_candidates()
    if w == "list":
        items = cands.by_status(None if a.status == "all" else a.status)
        if a.json:
            print(json.dumps([c.to_dict() for c in items]))
            return 0
        if not items:
            print("no building candidates" + ("" if a.status == "all" else f" with status {a.status}"))
            return 0
        for c in items:
            print(c.summary())
        return 0
    if w == "accept":
        if not a.ids and a.min_score is None:
            raise SystemExit("give candidate numbers (e.g. 1,3,5-8) or --min-score")
        feats = project.accept_buildings(_ids(a.ids) if a.ids else None, min_score=a.min_score, layer=a.layer)
        print(f"accepted {len(feats)} buildings into the vector layer")
        return 0
    if w == "reject":
        done = project.reject_buildings(_ids(a.ids))
        print(f"rejected {len(done)} candidates")
        return 0
    if w == "export":
        path = project.export_buildings(a.out, None if a.status == "all" else a.status)
        print(f"wrote {path}")
        return 0
    raise SystemExit(f"unknown command {w!r}")


def add_parser(sub) -> None:
    s = sub.add_parser("extract", help="semi-automatic building extraction: footprints on the walls, roof planes, "
                                       "LOD2; you accept or reject each candidate",
                       description="Candidates come from the DSM, the DTM, the classified cloud and the facade "
                                   "points of oblique photos. Nothing goes to a layer until you accept it.")
    ds = s.add_subparsers(dest="what", required=True)

    def cfg(p):
        p.add_argument("-c", "--config", default=".", help="project file or folder (default: .)")
        p.set_defaults(func=cmd_extract)
        return p

    p = cfg(ds.add_parser("buildings", help="find building candidates"))
    p.add_argument("--region", help="'boundary' or xmin,ymin,xmax,ymax (default: the whole DSM)")
    p.add_argument("--min-height", type=float, default=2.5, help="metres above the DTM (default 2.5)")
    p.add_argument("--min-area", type=float, default=20.0, help="smallest footprint in m2 (default 20)")
    p.add_argument("--res", type=float, help="working cell size in m (default: the DSM's)")
    p.add_argument("--no-walls", action="store_true", help="keep the roof outline (do not move edges onto walls)")
    p = cfg(ds.add_parser("list", help="list the candidates"))
    p.add_argument("--status", choices=["pending", "accepted", "rejected", "all"], default="all")
    p.add_argument("--json", action="store_true", help="print the candidates as JSON")
    p = cfg(ds.add_parser("accept", help="accept candidates into the building layer"))
    p.add_argument("ids", nargs="?", help="numbers, e.g. 1,3,5-8")
    p.add_argument("--min-score", type=float, help="accept every pending candidate with at least this score")
    p.add_argument("--layer", help="vector layer (default: BUILDING or BINA, made when missing)")
    p = cfg(ds.add_parser("reject", help="reject candidates (kept, so a new search leaves them out)"))
    p.add_argument("ids", help="numbers, e.g. 2,4")
    p = cfg(ds.add_parser("export", help="write LOD2 buildings: .json (CityJSON), .obj or .dxf (3D faces)"))
    p.add_argument("out")
    p.add_argument("--status", choices=["pending", "accepted", "rejected", "all"], default="accepted",
                   help="which candidates (default: accepted)")

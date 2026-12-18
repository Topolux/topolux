"""Coordinate system and processing parameters for the quality report.

Both are plain lists of ``(label, value)`` rows, grouped under a title, so
the HTML and the PDF show the same thing.
"""

from __future__ import annotations

import logging
import platform
import re
import subprocess
from pathlib import Path

from topolux.core import proc
from topolux.georef import crs as crsmod

log = logging.getLogger(__name__)

EXIF_CRS = "EPSG:4979"  # photo GPS tags: WGS 84 latitude, longitude, ellipsoidal height


_DSM_AREA = {"boundary": "processing area", "photos": "around the photo positions", "points": "all points"}


def _fmt(v) -> str:
    if v is None:
        return "–"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (list, tuple)):
        return ", ".join(_fmt(x) for x in v) if v else "–"
    return str(v)


def _deg(v: float) -> str:
    return f"{v:g}°"


# -- coordinate system --------------------------------------------------------------


def describe_crs(code: str | None) -> dict:
    """Name, datum, projection, units and heights of a CRS, as far as PROJ knows it.

    Returns ``{"code", "name", "kind", "rows": [(label, value)], "vertical", "warning"}``.
    """
    out: dict = {"code": code, "name": None, "kind": None, "rows": [], "vertical": None, "warning": None}
    if not code:
        return out
    enu = crsmod.parse_local_enu(code)
    if enu:
        lat, lon, h = enu
        out.update(name="Local east-north-up frame", kind="local")
        out["rows"] = [("Origin", f"{lat:.7f}°, {lon:.7f}°, {h:.3f} m (WGS 84, ellipsoidal height)"),
                       ("Axes", "x east, y north, z up, in metres")]
        out["vertical"] = "Ellipsoidal heights (WGS 84) above the origin height; no geoid model applied"
        return out
    if not crsmod.HAVE_PYPROJ:
        out["rows"] = [("Code", code)]
        return out
    import pyproj

    try:
        crs = pyproj.CRS.from_user_input(code)
    except pyproj.exceptions.CRSError as e:
        out["rows"] = [("Code", code)]
        out["warning"] = f"PROJ does not know this system: {str(e).splitlines()[0]}"
        return out
    horiz = crs.sub_crs_list[0] if crs.is_compound else crs
    vert = crs.sub_crs_list[1] if crs.is_compound and len(crs.sub_crs_list) > 1 else None
    epsg = crs.to_epsg()
    out.update(name=crs.name, kind=crs.type_name)
    rows = [("Name", crs.name), ("Code", f"EPSG:{epsg}" if epsg else code), ("Type", crs.type_name)]
    if horiz.datum is not None:
        rows.append(("Horizontal datum", horiz.datum.name))
    if horiz.ellipsoid is not None:
        e = horiz.ellipsoid
        rows.append(("Ellipsoid", f"{e.name} (a = {e.semi_major_metre:.3f} m, 1/f = {e.inverse_flattening:.9g})"))
    op = horiz.coordinate_operation if horiz.is_projected else None
    if op is not None:
        rows.append(("Projection", op.method_name))
        for p in op.params:
            label = "Central meridian" if p.name == "Longitude of natural origin" else p.name
            unit = "" if p.unit_name in ("unity", "") else (" m" if p.unit_name == "metre" else "")
            value = _deg(p.value) if p.unit_name == "degree" else f"{p.value:g}{unit}"
            rows.append((label, value))
    units = [a.unit_name for a in crs.axis_info]
    if units:
        rows.append(("Axis units", ", ".join(dict.fromkeys(units))))
    # heights: a vertical CRS converts ellipsoidal heights with a geoid model; any other keeps them
    if vert is not None:
        out["vertical"] = f"{vert.name} ({vert.datum.name if vert.datum else 'vertical datum'})"
        ok, how = _geoid_applied(crs)
        rows.append(("Height transformation", how))
        if not ok:
            out["warning"] = ("The geoid model of this system was not available, so PROJ left the heights "
                              "ellipsoidal (a ballpark transformation). Heights may be off by the geoid "
                              "undulation, tens of metres. Install the PROJ grid or enable PROJ_NETWORK.")
    elif len(crs.axis_info) >= 3 and crs.is_geographic:
        out["vertical"] = f"Ellipsoidal heights ({horiz.ellipsoid.name if horiz.ellipsoid else 'ellipsoid'})"
    else:
        ell = horiz.ellipsoid.name if horiz.ellipsoid else "the ellipsoid"
        out["vertical"] = (f"Ellipsoidal heights on {ell}; no geoid model applied (a compound system with a "
                           "vertical datum gives orthometric heights)")
    rows.append(("Heights", out["vertical"]))
    out["rows"] = rows
    return out


def _geoid_applied(crs) -> tuple[bool, str]:
    import pyproj

    try:
        t = pyproj.Transformer.from_crs("EPSG:4979", crs, always_xy=True)
        text = t.description or ""
    except Exception as e:  # noqa: BLE001 - PROJ raises several kinds
        return False, f"not available ({e})"
    return "ballpark" not in text.lower(), text


def zone_check(code: str, lat: float, lon: float) -> str | None:
    """A warning when the photos lie outside the area of use of the target system.

    Mostly a wrong map zone: a Transverse Mercator zone whose central meridian is
    far from the block. Nothing is changed; the warning names a better meridian.
    """
    if not code or not crsmod.HAVE_PYPROJ or crsmod.parse_local_enu(code):
        return None
    import pyproj

    try:
        crs = pyproj.CRS.from_user_input(code)
    except pyproj.exceptions.CRSError:
        return None
    horiz = crs.sub_crs_list[0] if crs.is_compound else crs
    area = crs.area_of_use or horiz.area_of_use
    if area is None:
        return None
    margin = 0.25  # degrees; blocks at the zone edge are fine
    inside = (area.west - margin <= lon <= area.east + margin) and (area.south - margin <= lat <= area.north + margin)
    if inside:
        return None
    text = (f"The photos are at {lat:.3f}° N, {lon:.3f}° E, outside the area of {crs.name} "
            f"({area.west:g}° to {area.east:g}° E, {area.south:g}° to {area.north:g}° N).")
    op = horiz.coordinate_operation if horiz.is_projected else None
    if op is not None and "Transverse Mercator" in op.method_name:
        params = {pp.name: pp.value for pp in op.params}
        cm = params.get("Longitude of natural origin")
        width = area.east - area.west
        if cm is not None:
            text += f" Its central meridian is {cm:g}° E."
            if width <= 3.5:
                fit = 3 * round(lon / 3)
            elif width <= 6.5:
                fit = 6 * ((lon + 180) // 6) - 177
            else:
                fit = None
            if fit is not None and fit != cm:
                text += f" A zone with central meridian {fit:g}° E fits these photos."
    return text + " Check the coordinate system; the products can be transformed to the right one."


def crs_section(cfg, acc: dict, recon_crs: str | None, local_frame: dict, offset=None) -> dict:
    """The coordinate system block of the report."""
    target = acc.get("target_crs") or recon_crs
    if not target:
        kind = "local, in metres" if local_frame.get("scale") else "arbitrary (not georeferenced)"
        return {"target": None, "name": kind, "rows": [("Coordinate system", kind)], "inputs": [],
                "products": [], "warnings": [], "vertical": None, "centre": None}
    d = describe_crs(target)
    warnings = [d["warning"]] if d["warning"] else []
    centre = None
    if offset is not None:
        try:
            llh = crsmod.transform([list(offset)], target, "EPSG:4979")[0]
            centre = (float(llh[0]), float(llh[1]))
        except Exception as e:  # noqa: BLE001 - PROJ and missing pyproj raise several kinds
            log.debug("no block centre for the zone check: %s", e)
    if centre is not None:
        z = zone_check(target, *centre)
        if z:
            warnings.append(z)
    inputs = []
    pos = cfg.positions
    if pos.source == "exif":
        inputs.append(("Photo positions", f"{_crs_label(EXIF_CRS)}, from the GPS tags of the photos"))
    elif pos.source == "file":
        name = Path(pos.file).name if pos.file else "file"
        inputs.append(("Photo positions", f"{_crs_label(pos.crs)}, from {name}"))
    elif pos.source == "gnss":
        inputs.append(("Photo positions", f"{_crs_label(EXIF_CRS)}, solved from raw GNSS data "
                                          f"({cfg.gnss.solver}, {cfg.gnss.solution})"))
    else:
        inputs.append(("Photo positions", "not used"))
    if cfg.control.file is not None:
        inputs.append(("Control points", f"{_crs_label(cfg.control.crs or target)}, from "
                                         f"{Path(cfg.control.file).name}"))
    rows, vertical = list(d["rows"] or [("Code", target)]), d["vertical"]
    if (acc.get("gcp_stats") or {}).get("n", 0) >= 3 and vertical:
        # three or more GCPs place the model: its heights are those of the control point file
        vertical = (f"{vertical}. The model heights follow the GCP heights, so they are in the height system "
                    "of the control point file")
        rows = [(k, vertical if k == "Heights" else v) for k, v in rows]
    products = [("Point cloud, DSM, DTM, orthomosaic, contours, vectors", _crs_label(target)),
                ("PLY and mesh files", "same system, minus the offset written in each file")]
    return {"target": target, "name": d["name"] or target, "rows": rows,
            "inputs": inputs, "products": products, "warnings": warnings, "vertical": vertical,
            "centre": list(centre) if centre else None}


def _crs_label(code: str) -> str:
    if crsmod.parse_local_enu(code):
        return "local east-north-up frame"
    if crsmod.HAVE_PYPROJ:
        import pyproj

        try:
            return f"{code} ({pyproj.CRS.from_user_input(code).name})"
        except pyproj.exceptions.CRSError:
            pass
    return code


# -- processing parameters ----------------------------------------------------------


def processing_parameters(cfg, metrics: dict, acc: dict) -> list[dict]:
    """Settings the run used, grouped: ``[{"title", "rows": [(label, value)]}]``."""
    m = metrics
    groups: list[dict] = []

    def group(title, rows):
        rows = [(k, _fmt(v)) for k, v in rows if v is not None]
        if rows:
            groups.append({"title": title, "rows": rows})

    imp = m.get("import", {})
    p = cfg.project
    group("Project", [
        ("Mode", p.mode),
        ("Photos", imp.get("images")),
        ("Cameras", imp.get("cameras")),
        ("Photos left out", len(p.exclude) if p.exclude else None),
        ("Masks", Path(p.masks).name if p.masks else None),
        ("Processing area", Path(p.boundary).name if p.boundary else None),
    ])

    pos = cfg.positions
    rows = [("Source", pos.source)]
    if pos.source != "none":
        rows += [("Photos with a position", imp.get("with_position")),
                 ("Horizontal / vertical sigma (m)", f"{_fmt(pos.sigma_h)} / {_fmt(pos.sigma_v)}"
                  if pos.sigma_h is not None or pos.sigma_v is not None else "from the photos or the file"),
                 ("Lever arm x, y, z (m)", pos.lever_arm if any(pos.lever_arm) else None),
                 ("Lever arm solved", pos.estimate_lever_arm or None),
                 ("Time offset (s)", pos.time_offset_s or None),
                 ("Time offset solved", pos.estimate_time_offset or None)]
    if pos.source == "gnss":
        g = cfg.gnss
        rows += [("GNSS solver", g.solver), ("GNSS solution", g.solution),
                 ("GNSS sigma floor h / v (m)", f"{g.sigma_h:g} / {g.sigma_v:g}"),
                 ("Base station", "yes" if g.base_obs else "no")]
    group("Camera positions", rows)

    gst, cst = acc.get("gcp_stats") or {}, acc.get("cp_stats") or {}
    if cfg.control.file is not None or gst or cst:
        group("Control points", [
            ("File", Path(cfg.control.file).name if cfg.control.file else None),
            ("Ground control points used", gst.get("n", 0)),
            ("Check points", cst.get("n", 0)),
            ("Image measurement sigma (px)", cfg.adjust.gcp_sigma_px),
        ])

    s, sfm = cfg.sfm, m.get("sfm", {})
    n_cam = sfm.get("cameras") or len(acc.get("intrinsics") or [])
    group("Matching and alignment", [
        ("Engine", sfm.get("engine") or s.backend),
        ("Mapper", sfm.get("mapper") or s.mapper),
        ("Camera model", s.camera_model),
        ("One camera for all photos", _one_camera(s.single_camera, n_cam)),
        ("Largest image side (px)", s.max_image_size),
        ("Features per photo (at most)", s.max_num_features),
        ("Pair selection", sfm.get("pairing") or s.pairing),
        ("Neighbours per photo", s.neighbors if (sfm.get("pairing") or s.pairing).startswith("spatial") else None),
        ("Image pairs matched", sfm.get("pairs")),
        ("Image pairs with verified matches", sfm.get("verified_pairs")),
        ("GPU", sfm.get("gpu") if "gpu" in sfm else s.use_gpu),
    ])

    a, adj = cfg.adjust, m.get("adjust", {})
    rs = acc.get("rolling_shutter") or {}
    rows = [("Georeferencing", cfg.georef.method), ("Bundle adjustment", a.enabled)]
    if a.enabled:
        rows += [("Calibration refined", a.refine_intrinsics),
                 ("Camera positions as constraints", acc.get("positions_used", a.use_positions)),
                 ("Tie point sigma (px)", a.observation_sigma_px),
                 ("Robust loss (sigma)", a.huber or "off"),
                 ("Outlier limit (sigma)", a.outlier_px),
                 ("Rounds", a.rounds),
                 ("Solver", adj.get("solver")),
                 ("Rolling shutter", f"corrected for {rs['images']} photos" if rs.get("enabled")
                  else ("off" if a.rolling_shutter is False else "not needed")),
                 ("Readout time (ms)", a.readout_ms)]
    group("Georeferencing and bundle adjustment", rows)

    rig, rplan = acc.get("rig") or {}, (m.get("import") or {}).get("rig") or {}
    if rig.get("enabled") or rplan.get("active") or cfg.rig.preset or cfg.rig.mode == "on":
        rows = [("Rig", cfg.rig.mode), ("Preset", cfg.rig.preset or None)]
        if rig.get("enabled"):
            rows += [("Cameras", len(rig.get("sensors", [])) + 1),
                     ("Frames (photos of one moment)", rig.get("frames")),
                     ("Photos of one moment by", rplan.get("frames_by") or cfg.rig.frames_by),
                     ("Reference camera", rig.get("reference")),
                     ("Rig constants", rig.get("constants")),
                     ("Photos tied to the rig", rig.get("photos_tied")),
                     ("Photos with their own pose", rig.get("photos_own_pose")),
                     ("Rotation sigma prior (deg)", cfg.rig.rotation_sigma_deg),
                     ("Offset sigma prior (m)", cfg.rig.offset_sigma_m)]
        else:
            rows.append(("Used", rplan.get("reason") or "no"))
        group("Camera rig", rows)

    d, dm = cfg.dense, m.get("dense", {})
    if d.enabled:
        group("Dense matching", [
            ("Method", dm.get("engine") or d.backend),
            ("Setting", d.backend),
            ("Preset", dm.get("preset") or d.preset),
            ("Image size (px)", dm.get("image_size")),
            ("Wanted point spacing (m)", d.resolution),
            ("Nadir / oblique photos", f"{dm['nadir_images']} / {dm['oblique_images']}"
             if "nadir_images" in dm else None),
            ("Stereo pairs", dm.get("pairs")),
            ("Depth maps", dm.get("depth_maps")),
            ("Points", dm.get("points")),
        ])

    dsm = m.get("dsm", {})
    if cfg.dsm.enabled and dsm:
        group("Surface model (DSM)", [
            ("Resolution (m)", dsm.get("resolution_m")),
            ("Resolution setting", cfg.dsm.resolution if cfg.dsm.resolution else "2 x ground sampling distance"),
            ("Cell value", cfg.dsm.reducer),
            ("From", cfg.dsm.source + " cloud"),
            ("Hole filling passes", cfg.dsm.fill_iterations),
            ("Area", _DSM_AREA.get(dsm.get("area"), dsm.get("area"))),
            ("Area widened around the photos by (m)", round(dsm["area_widen_m"], 1)
             if dsm.get("area_widen_m") is not None else None),
            ("Points outside the area (%)", round(100 * dsm["points_outside_fraction"], 2)
             if dsm.get("points_outside_fraction") is not None else None),
            ("Resolution asked for (m)", dsm.get("requested_resolution_m")),
        ])
    dtm = m.get("dtm", {})
    if dtm:
        group("Terrain model (DTM)", [("Filter cell (m)", dtm.get("filter_cell_m")),
                                      ("Ground points (%)", round(100 * dtm.get("ground_fraction", 0.0), 1))])
    ortho = m.get("ortho", {})
    if cfg.ortho.enabled and ortho:
        o = cfg.ortho
        group("Orthomosaic", [("Resolution (m)", ortho.get("resolution_m")),
                              ("True orthophoto", o.true_ortho),
                              ("Seam blending", o.blend),
                              ("Image border left out", o.edge_margin)])
    ct = m.get("contours", {})
    if ct:
        group("Contours", [("Interval (m)", ct.get("interval_m")), ("Lines", ct.get("lines"))])
    mesh = m.get("mesh", {})
    if mesh:
        group("Mesh", [("Method", mesh.get("backend") or cfg.mesh.backend), ("Texture", cfg.mesh.texture),
                       ("Faces", mesh.get("faces"))])
    return groups


def software_versions(metrics: dict) -> list[tuple[str, str]]:
    """Versions of Topolux and the main libraries that the run used."""
    from topolux import __version__

    rows = [("Topolux", __version__)]
    colmap = colmap_version((metrics.get("sfm") or {}).get("colmap"))
    if colmap:
        rows.append(("COLMAP", colmap))
    for mod in ("pycolmap", "numpy", "pyproj", "rasterio", "laspy", "reportlab"):
        v = _module_version(mod)
        if v:
            rows.append((mod, v))
    if crsmod.HAVE_PYPROJ:
        import pyproj

        rows.append(("PROJ", pyproj.proj_version_str))
    rows.append(("Python", platform.python_version()))
    return rows


def _module_version(name: str) -> str | None:
    try:
        from importlib.metadata import PackageNotFoundError, version
    except ImportError:  # pragma: no cover
        return None
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def colmap_version(exe: str | None) -> str | None:
    """COLMAP version of the program the SfM stage ran, or None."""
    if not exe:
        return None
    from topolux.sfm import locate

    if exe == "pycolmap":
        v = locate.pycolmap_version()
        return f"{v} (pycolmap)" if v else None
    rec = locate.installed_record()
    if rec and str(Path(rec.get("exe", ""))) == str(Path(exe)):
        return str(rec.get("version") or "") or None
    try:
        out = proc.run([exe, "help"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"COLMAP\s+([0-9][^\s]*)", (out.stdout or "") + (out.stderr or ""))
    return m.group(1) if m else None


def _one_camera(forced: bool, cameras) -> str:
    """Whether all photos share one camera: set in the project, or because the photos come from one camera."""
    if forced:
        return "yes (set in the project)"
    if cameras == 1:
        return "yes (all photos come from one camera)"
    return f"no ({cameras} cameras)" if cameras else "no"

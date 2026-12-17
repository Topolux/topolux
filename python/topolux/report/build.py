"""Quality report: collect run data, write ``report.json`` and ``report.html``."""

from __future__ import annotations

import base64
import datetime as _dt
import json
import logging
import platform
from pathlib import Path

import numpy as np

from topolux import __version__, accel
from topolux.core.model import Reconstruction
from topolux.report import charts, info, quality

log = logging.getLogger(__name__)

TEMPLATE_NAME = "report.html.j2"


def _load_json(path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError, TypeError):
        return {}


def _png_data_uri(path: Path) -> str | None:
    if path is None or not Path(path).exists():
        return None
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def collect(ctx, out_dir: Path | None = None) -> dict:
    """Everything the report shows.

    Plain JSON-ready data, plus ``figures`` (vector drawings for the HTML and
    the PDF) and ``rasters`` (PNG files of the maps); pictures written on the
    way (the overlap map) go to ``out_dir``.
    """
    cfg = ctx.config
    manifest = _load_json(ctx.workdir / "manifest.json")
    acc = _load_json(ctx.artifact("accuracy_final"))
    recon = Reconstruction.load(ctx.artifact("oriented"))
    m = ctx.metrics
    data: dict = {
        "project": cfg.project.name,
        "created": _dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z"),
        "version": __version__,
        "system": {"python": platform.python_version(), "platform": platform.platform(),
                   "kernels": accel.backend_name(), "threads": ctx.threads},
        "metrics": m,
        "timings": {k: v.get("seconds") for k, v in manifest.get("stages", {}).items()},
        "georef": acc,
        "cameras": [],
        "warnings": [],
    }
    ims = m.get("import", {})
    if ims.get("warning_heights"):
        data["warnings"].append(ims["warning_heights"] + "; absolute heights may be offset by the geoid "
                                "undulation unless GCPs are used.")
    sfm = m.get("sfm", {})
    if sfm and sfm.get("images") and sfm.get("registered", 0) < sfm["images"]:
        data["warnings"].append(f"{sfm['images'] - sfm['registered']} of {sfm['images']} images were not "
                                "registered by SfM.")
    if acc.get("position_outliers"):
        data["warnings"].append(f"{len(acc['position_outliers'])} camera positions were rejected as outliers.")
    if acc.get("control_not_triangulated"):
        data["warnings"].append("Control points with fewer than two measurements: "
                                + ", ".join(acc["control_not_triangulated"]))
    data["warnings"] += [str(w) for w in acc.get("warnings") or []]
    if m.get("dense", {}).get("engine") == "sparse":
        what = "The DSM and orthomosaic use" if cfg.dsm.enabled else "The mesh uses"
        data["warnings"].append(f"{what} the sparse tie points; set backend = \"auto\" or \"sgm\" in [dense] "
                                "for a dense cloud.")
    lf = acc.get("local_frame") or (acc if str(acc.get("method", "")).startswith("local") else {})
    ignored = acc.get("positions_ignored") or lf.get("positions_ignored")
    if ignored:
        data["warnings"].append("The GPS positions of the photos were not used: " + str(ignored))
    if lf.get("warning"):
        data["warnings"].append("Local frame: " + str(lf["warning"]) + ". Add a scale bar, a known distance or "
                                "ArUco targets with scale.target_size.")
    data["local_frame"] = {k: lf.get(k) for k in ("method", "scale", "axes") if lf.get(k) is not None}
    georef = bool(acc.get("target_crs")) or recon.frame.is_georeferenced
    data["crs"] = info.crs_section(cfg, acc, recon.frame.crs if georef else None, data["local_frame"],
                                   recon.frame.offset if georef else None)
    data["warnings"] = data["crs"]["warnings"] + data["warnings"]
    data["parameters"] = info.processing_parameters(cfg, m, acc)
    data["software"] = info.software_versions(m)
    data["distances"] = acc.get("distances") or []
    data["scale_stats"] = acc.get("scale_stats") or {}
    data["check_stats"] = acc.get("check_stats") or {}
    for cam in recon.cameras.values():
        n = sum(1 for i in recon.poses if recon.images[i].camera_id == cam.id)
        b = cam.brown
        data["cameras"].append({"id": cam.id, "label": cam.label, "model": cam.model,
                                "size": f"{cam.width} x {cam.height}", "images": n,
                                "params": {k: float(v) for k, v in zip(
                                    ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"), b[:9])}})
    off = np.asarray(recon.frame.offset)
    ids = recon.registered_ids
    centers = recon.centers(ids) + off if ids else np.zeros((0, 3))
    pts = recon.points + off if len(recon.points) else np.zeros((0, 3))
    ctrl = [(r["name"], r["x"], r["y"], "gcp") for r in acc.get("gcp_residuals", [])]
    ctrl += [(r["name"], r["x"], r["y"], "cp") for r in acc.get("cp_residuals", [])]
    figures: dict = {"top_view": charts.top_view(centers, pts, ctrl)}
    rasters: dict = {}
    data["top_view_svg"] = figures["top_view"].svg("topview") if figures["top_view"] else ""
    for key, art, name in (("ortho_preview", "ortho", "orthomosaic_preview.png"),
                           ("dsm_preview", "dsm", "dsm_preview.png"),
                           ("dtm_preview", "dtm", "dtm_preview.png")):
        p = Path(ctx.artifacts[art]).parent / name if art in ctx.artifacts else None
        data[key] = _png_data_uri(p) if p else None
        if data[key]:
            rasters[key] = p
    data["photo_check"] = _photo_check(ctx)
    if data["photo_check"] and ctx.artifacts.get("check_coverage"):
        rasters["coverage"] = Path(ctx.artifacts["check_coverage"])
    _quality(ctx, recon, acc, data, figures, rasters, out_dir)
    data["outputs"] = {k: str(v) for k, v in ctx.artifacts.items()}
    data["figures"] = figures
    data["rasters"] = rasters
    return data


def _quality(ctx, recon: Reconstruction, acc: dict, data: dict, figures: dict, rasters: dict, out_dir) -> None:
    """Overlap, photo statistics, residuals, calibration precision and control residual vectors."""
    cfg = ctx.config
    # photos: keypoints and matches from the COLMAP database of the SfM stage, tie points from the model
    db = Path(ctx.artifact("sparse")).parent / "work" / "database.db" if "sparse" in ctx.artifacts else None
    rows = quality.photo_stats(recon, db)
    data["photos"] = {"summary": quality.photo_summary(rows), "rows": rows}
    # reprojection residuals of the final model
    res = quality.residual_report(recon)
    data["residuals"] = res
    if res:
        figures["histogram"] = charts.histogram(res["histogram"])
        for g in res["cameras"]:
            figures[f"field_{g['camera']}"] = charts.residual_field(g)
    # overlap
    data["overlap"] = None
    try:
        data["overlap"] = _overlap(ctx, recon, cfg.report.overlap_cell_m, out_dir, rasters)
    except (OSError, ValueError) as e:
        log.warning("no overlap map: %s", e)
    # control residual vectors
    ctrl = [dict(r, role="gcp") for r in acc.get("gcp_residuals", [])]
    ctrl += [dict(r, role="cp") for r in acc.get("cp_residuals", [])]
    figures["control"] = charts.control_vectors(ctrl) if ctrl else None
    # calibration precision
    prec = acc.get("precision") or {}
    data["precision"] = {k: v for k, v in prec.items() if k != "cameras"} if prec else {}
    data["precision_cameras"] = prec.get("cameras", [])
    for c in acc.get("intrinsics", []):
        # the radial terms and the principal point with the decentring terms are always coupled; a
        # focal length tied to another parameter is what moves heights, so only that is a warning
        focal = [(a, b, r) for a, b, r in c.get("high_correlation", [])
                 if {a, b} & {"fx", "fy"} and {a, b} != {"fx", "fy"}]
        if focal:
            pairs = ", ".join(f"{a}/{b} ({r:+.2f})" for a, b, r in focal)
            data["warnings"].append(f"Camera {c.get('label') or c.get('camera')}: the focal length is strongly "
                                    f"correlated with other calibration parameters, {pairs}. Heights may carry a "
                                    "scale error; oblique photos, a second flight height or GCPs at different "
                                    "heights separate them.")
    ov = data["overlap"]
    if ov and ov.get("method") == "visibility" and ov.get("good_fraction") is not None and ov["good_fraction"] < 0.5:
        data["warnings"].append(f"Only {ov['good_fraction'] * 100:.0f} % of the surface is seen by "
                                f"{quality.GOOD_OVERLAP} or more photos; results may be less reliable there.")


def _overlap(ctx, recon: Reconstruction, cell: float, out_dir, rasters: dict) -> dict | None:
    if "dsm_grid" in ctx.artifacts:
        from topolux.raster import tiles

        dsm, spec = tiles.open_grid(ctx.artifact("dsm_grid"))
        count, ospec = quality.overlap_counts(recon, dsm, spec, cell)
        method = "visibility"
    else:
        got = quality.track_counts(recon, cell)
        if got is None:
            return None
        count, ospec = got
        method = "tie_points"
    out = {"method": method, "cell_m": float(ospec.res), "rows": int(ospec.nrows), "cols": int(ospec.ncols),
           **quality.overlap_stats(count)}
    if out_dir is not None:
        png = quality.write_png(quality.count_rgba(count), Path(out_dir) / "overlap.png")
        np.save(Path(out_dir) / "overlap.npy", count)
        ospec.save(Path(out_dir) / "overlap.json")
        rasters["overlap"] = png
        out["png"] = _png_data_uri(png)
    return out


def _photo_check(ctx, max_rows: int = 30) -> dict | None:
    """Summary, notes, coverage map and photos with warnings of the photo check."""
    if "check" not in ctx.artifacts:
        return None
    d = _load_json(ctx.artifact("check"))
    if not d:
        return None
    flagged = [{"name": p["name"], "excluded": p.get("excluded", False),
                "texts": [i["text"] for i in p.get("issues", []) if i.get("severity") == "warning"]}
               for p in d.get("photos", []) if any(i.get("severity") == "warning" for i in p.get("issues", []))]
    cov = ctx.artifacts.get("check_coverage")
    return {"summary": d.get("summary", {}), "notes": d.get("notes", []), "flagged": flagged[:max_rows],
            "more": max(0, len(flagged) - max_rows), "coverage": _png_data_uri(cov) if cov else None}


def render_html(data: dict) -> str:
    from jinja2 import Environment, PackageLoader, select_autoescape

    env = Environment(loader=PackageLoader("topolux.report", "templates"), autoescape=select_autoescape())
    env.filters["num"] = _num
    svgs = {k: v.svg() for k, v in data.get("figures", {}).items() if v is not None}
    return env.get_template(TEMPLATE_NAME).render(**data, svgs=svgs)


def _num(v, digits: int = 3) -> str:
    if v is None:
        return "–"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}".replace(",", " ")
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return str(v)


def write_report(ctx, out_dir: Path) -> Path:
    from topolux.georef.accuracy import write_accuracy_csv

    out_dir = Path(out_dir)
    data = collect(ctx, out_dir)
    data["pdf_name"] = "report.pdf" if ctx.config.report.pdf else None
    data["accuracy_csv"] = None
    if data["georef"].get("gcp_residuals") or data["georef"].get("cp_residuals"):
        write_accuracy_csv(out_dir / "accuracy.csv", data["georef"])
        data["accuracy_csv"] = "accuracy.csv"
    (out_dir / "report.json").write_text(json.dumps(plain_data(data), indent=1, default=str))
    html = out_dir / "report.html"
    html.write_text(render_html(data), encoding="utf-8")
    pdf = out_dir / "report.pdf"
    pdf.unlink(missing_ok=True)
    if ctx.config.report.pdf:
        from topolux.report.pdf import write_pdf

        try:
            write_pdf(data, pdf)
        except ImportError as e:  # reportlab is a dependency; a broken install still gets the HTML
            log.warning("no PDF report: %s", e)
    return html


def plain_data(data: dict) -> dict:
    """``report.json``: the data without drawings and embedded pictures."""
    skip = ("top_view_svg", "ortho_preview", "dsm_preview", "dtm_preview", "figures", "rasters")
    plain = {k: v for k, v in data.items() if k not in skip}
    if plain.get("photo_check"):
        plain["photo_check"] = {k: v for k, v in plain["photo_check"].items() if k != "coverage"}
    if plain.get("overlap"):
        plain["overlap"] = {k: v for k, v in plain["overlap"].items() if k != "png"}
    return plain

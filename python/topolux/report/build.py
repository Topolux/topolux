"""Quality report: collect run data, write ``report.json`` and ``report.html``."""

from __future__ import annotations

import base64
import datetime as _dt
import json
import platform
from pathlib import Path

import numpy as np

from topolux import __version__, accel
from topolux.core.model import Reconstruction
from topolux.report.svg import top_view_svg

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


def collect(ctx) -> dict:
    """Everything the report shows, as plain JSON-ready data."""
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
    unreg = [im.prior for i, im in recon.images.items() if i not in recon.poses and im.prior is not None]
    pts = recon.points + off if len(recon.points) else np.zeros((0, 3))
    ctrl = [(r["name"], r["x"], r["y"], "gcp") for r in acc.get("gcp_residuals", [])]
    ctrl += [(r["name"], r["x"], r["y"], "cp") for r in acc.get("cp_residuals", [])]
    data["top_view_svg"] = top_view_svg(centers, pts, ctrl, len(unreg))
    for key, art, name in (("ortho_preview", "ortho", "orthomosaic_preview.png"),
                           ("dsm_preview", "dsm", "dsm_preview.png"),
                           ("dtm_preview", "dtm", "dtm_preview.png")):
        p = Path(ctx.artifacts[art]).parent / name if art in ctx.artifacts else None
        data[key] = _png_data_uri(p) if p else None
    data["photo_check"] = _photo_check(ctx)
    data["outputs"] = {k: str(v) for k, v in ctx.artifacts.items()}
    return data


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
    return env.get_template(TEMPLATE_NAME).render(**data)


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

    data = collect(ctx)
    out_dir = Path(out_dir)
    data["accuracy_csv"] = None
    if data["georef"].get("gcp_residuals") or data["georef"].get("cp_residuals"):
        write_accuracy_csv(out_dir / "accuracy.csv", data["georef"])
        data["accuracy_csv"] = "accuracy.csv"
    plain = {k: v for k, v in data.items() if k not in ("top_view_svg", "ortho_preview", "dsm_preview", "dtm_preview")}
    if plain.get("photo_check"):
        plain["photo_check"] = {k: v for k, v in plain["photo_check"].items() if k != "coverage"}
    (out_dir / "report.json").write_text(json.dumps(plain, indent=1, default=str))
    html = out_dir / "report.html"
    html.write_text(render_html(data), encoding="utf-8")
    return html

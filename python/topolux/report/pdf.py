"""PDF quality report from the same data as the HTML report (ReportLab, BSD licence)."""

from __future__ import annotations

import os
from pathlib import Path

FONT = "TopoluxSans"
FONT_BOLD = "TopoluxSans-Bold"
INTR = ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "p1", "p2")


def _fonts() -> tuple[str, str]:
    """Bitstream Vera, shipped with ReportLab, has the Turkish letters the base PDF fonts lack."""
    import reportlab
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    if FONT in pdfmetrics.getRegisteredFontNames():
        return FONT, FONT_BOLD
    d = Path(reportlab.__file__).parent / "fonts"
    try:
        pdfmetrics.registerFont(TTFont(FONT, str(d / "Vera.ttf")))
        pdfmetrics.registerFont(TTFont(FONT_BOLD, str(d / "VeraBd.ttf")))
    except Exception:  # pragma: no cover - a ReportLab without its fonts
        return "Helvetica", "Helvetica-Bold"
    return FONT, FONT_BOLD


def _n(v, digits: int = 3) -> str:
    from topolux.report.build import _num

    return _num(v, digits)


SPEED_SOURCES = {"photo": "the photo metadata", "positions": "the GNSS positions", "model": "the model"}


def rig_summary(rig: dict) -> str:
    """One paragraph on the camera rig of the bundle adjustment."""
    text = (f"{rig.get('frames')} frames of {len(rig.get('sensors', [])) + 1} cameras fixed to each other"
            + (f" ({rig['preset']})" if rig.get("preset") else "")
            + f": {rig.get('photos_tied')} photos take their pose from the {rig.get('reference')} camera"
            + " of their frame")
    if rig.get("photos_own_pose"):
        text += f", {rig['photos_own_pose']} photos outside the rig keep their own"
    return text + f". Rig constants {rig.get('constants')}; rotations and offsets relative to the reference camera."


def shutter_summary(rs: dict) -> str:
    """One paragraph on the rolling shutter correction of the bundle adjustment."""
    text = f"{rs.get('images', 0)} photos corrected"
    if rs.get("images_without_speed"):
        text += f" ({rs['images_without_speed']} without a flight speed left uncorrected)"
    src = ", ".join(f"{SPEED_SOURCES.get(k, k)}: {n}" for k, n in (rs.get("speed_from") or {}).items())
    text += (f". Flight speed {_n(rs.get('speed_m_s'), 1)} m/s (prior from {src}), fitted "
             f"{_n(rs.get('speed_fitted_m_s'), 1)} m/s and {_n(rs.get('rotation_deg_s'), 2)} °/s.")
    ef = rs.get("effect") or {}
    if ef:
        text += (f" The motion during the readout moved image points by {_n(ef.get('median_px'), 2)} px (median of "
                 f"the largest shift per photo, at most {_n(ef.get('max_px'), 2)} px); the orientations, orthophotos "
                 "and check points include it, dense matching uses the corrected mid-readout orientations without it.")
    return text


def write_pdf(data: dict, path: Path) -> Path:
    from xml.sax.saxutils import escape

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        Image,
        KeepTogether,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    font, bold = _fonts()
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontName=font, fontSize=9, leading=12)
    small = ParagraphStyle("s", parent=body, fontSize=8, leading=10, textColor=colors.HexColor("#6b7280"))
    warn = ParagraphStyle("w", parent=body, backColor=colors.HexColor("#fffbeb"), borderPadding=4,
                          textColor=colors.HexColor("#92400e"))
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontName=bold, fontSize=18, alignment=0, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName=bold, fontSize=13, spaceBefore=10, spaceAfter=4)
    h3 = ParagraphStyle("h3", parent=ss["Heading3"], fontName=bold, fontSize=10, spaceBefore=6, spaceAfter=3)
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=16 * mm,
                            bottomMargin=18 * mm, title=f"{data.get('project', '')} - Topolux quality report",
                            author="Topolux", creator=f"Topolux {data.get('version', '')}")
    width = A4[0] - 32 * mm
    story: list = []

    def P(text, style=body):
        return Paragraph(escape(str(text)), style)

    def table(rows, header=True, col_widths=None, first_left=True):
        cells = [[P(c, body) if isinstance(c, str) and len(c) > 40 else c for c in r] for r in rows]
        t = Table(cells, colWidths=col_widths, repeatRows=1 if header else 0, hAlign="LEFT")
        st = [("FONTNAME", (0, 0), (-1, -1), font), ("FONTSIZE", (0, 0), (-1, -1), 8),
              ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#e5e7eb")),
              ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
              ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
        if header:
            st += [("FONTNAME", (0, 0), (-1, 0), bold), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f3f4f6"))]
        else:
            st += [("FONTNAME", (0, 0), (0, -1), bold), ("ALIGN", (1, 0), (-1, -1), "LEFT")]
        t.setStyle(TableStyle(st))
        return t

    def picture(p, max_w=width, max_h=110 * mm):
        from PIL import Image as PILImage

        with PILImage.open(p) as im:
            w, h = im.size
        s = min(max_w / w, max_h / h)
        return Image(str(p), w * s, h * s)

    def figure(key, caption, max_w=width):
        fig = data.get("figures", {}).get(key)
        if fig is None:
            return
        story.append(KeepTogether([fig.drawing(max_w, font), P(caption, small), Spacer(1, 4)]))

    m = data.get("metrics", {})
    sfm = m.get("sfm", {})
    g = data.get("georef", {})
    crs = data.get("crs") or {}
    crs_line = str(crs.get("name") or "")
    if crs.get("target") and crs["target"] != crs.get("name"):
        crs_line += f" ({crs['target']})"
    story += [P(data.get("project", ""), h1), P(crs_line, body),
              P(f"Topolux {data.get('version', '')} · {data.get('created', '')} · "
                f"{data.get('system', {}).get('kernels', '')} kernels", small), Spacer(1, 6)]
    # -- summary --------------------------------------------------------------
    rp = sfm.get("reprojection_px", {})
    rows = [["Images registered", f"{sfm.get('registered', 0)} / {sfm.get('images', 0)}"],
            ["Tie points", _n(sfm.get("points"))],
            ["Mean reprojection error (SfM)", f"{_n(rp.get('mean'), 2)} px"]]
    if g.get("reprojection_px"):
        rows.append(["Reprojection error RMS after adjustment", f"{_n(g['reprojection_px'].get('rms'), 3)} px"])
    dsm = m.get("dsm", {})
    if dsm.get("gsd_m"):
        rows.append(["Ground sampling distance", f"{_n(dsm['gsd_m'] * 100, 2)} cm"])
    if dsm.get("area_m2"):
        rows.append(["Area covered", f"{_n(dsm['area_m2'] / 10000, 2)} ha"])
    ov = data.get("overlap") or {}
    if ov.get("median") is not None:
        rows.append(["Overlap (median photos per spot)", f"{_n(ov['median'], 0)}, "
                     f"{_n((ov.get('good_fraction') or 0) * 100, 0)} % of the area with 5 or more"])
    for key, label in (("gcp_stats", "GCP RMSE XY / Z"), ("cp_stats", "Check point RMSE XY / Z")):
        st = g.get(key) or {}
        if st.get("n"):
            rows.append([label, f"{_n(st['rmse_xy'] * 100, 1)} / {_n(st['rmse_z'] * 100, 1)} cm ({st['n']} points)"])
    story += [P("Summary", h2), table(rows, header=False, col_widths=[70 * mm, width - 70 * mm])]
    for w in data.get("warnings", []):
        story += [Spacer(1, 4), P(w, warn)]

    cell = ParagraphStyle("c", parent=body, fontSize=8, leading=10)
    cell_b = ParagraphStyle("cb", parent=cell, fontName=bold)

    def kv_table(rows):
        return table([[Paragraph(escape(str(k)), cell_b), Paragraph(escape(str(v)), cell)] for k, v in rows],
                     header=False, col_widths=[60 * mm, width - 60 * mm])

    # -- coordinate system ----------------------------------------------------
    if crs.get("rows"):
        story += [P("Coordinate system", h2), kv_table(crs["rows"])]
        if crs.get("inputs") or crs.get("products"):
            both = list(crs.get("inputs", [])) + list(crs.get("products", []))
            story += [P("Inputs and products", h3), kv_table(both)]
    # -- overview -------------------------------------------------------------
    story.append(P("Overview", h2))
    figure("top_view", "Camera centres (blue), tie points (grey), GCPs (red), check points (green).", 120 * mm)
    ras = data.get("rasters", {})
    if ras.get("overlap"):
        what = ("Photos that see each spot of the surface" if ov.get("method") == "visibility"
                else "Photos per tie point (median in each cell, no surface model)")
        story.append(KeepTogether([picture(ras["overlap"], 120 * mm), P(
            f"{what}: red 1, orange 2, yellow 3 or 4, green 5 or more; cells of {_n(ov.get('cell_m'), 2)} m.",
            small)]))
    for key, caption in (("ortho_preview", "Orthomosaic."), ("dsm_preview", "Digital surface model."),
                         ("dtm_preview", "Digital terrain model (ground only).")):
        if ras.get(key):
            story.append(KeepTogether([Spacer(1, 6), picture(ras[key], width, 95 * mm), P(caption, small)]))
    # -- photo check and photos -------------------------------------------------
    pc = data.get("photo_check")
    if pc:
        s = pc.get("summary", {})
        rows = [["Photos checked", f"{_n(s.get('checked'))} of {_n(s.get('photos'))}"],
                ["Photos with warnings", _n(s.get("flagged"))]]
        if s.get("forward_overlap") is not None:
            side = f"{_n(s['side_overlap'] * 100, 0)} %" if s.get("side_overlap") is not None else "–"
            rows.append(["Forward / side overlap (estimated)", f"{_n(s['forward_overlap'] * 100, 0)} % / {side}"])
        story += [P("Photo check (before processing)", h2), table(rows, header=False,
                                                                 col_widths=[70 * mm, width - 70 * mm])]
        for n in pc.get("notes", []):
            story += [Spacer(1, 3), P(n.get("text", ""), warn)]
        if pc.get("flagged"):
            story += [Spacer(1, 4), table([["Photo", "Warnings"]] + [
                [f["name"] + (" (left out)" if f.get("excluded") else ""), P("; ".join(f["texts"]))]
                for f in pc["flagged"]], col_widths=[50 * mm, width - 50 * mm])]
    ph = data.get("photos") or {}
    if ph.get("rows"):
        s = ph.get("summary", {})
        rows = [["Keypoints per photo (median)", _n(s.get("keypoints_median"), 0)]]
        if s.get("matches_median") is not None:
            rows.append(["Verified matches per photo (median)", _n(s["matches_median"], 0)])
        rows.append(["3D tie points per photo (median)", _n(s.get("tie_points_median"), 0)])
        story += [P("Photos", h2), table(rows, header=False, col_widths=[70 * mm, width - 70 * mm])]
        weakest = sorted(ph["rows"], key=lambda r: (r["registered"], r["tie_points"]))[:12]
        story += [P("Photos with the fewest tie points", h3), table(
            [["Photo", "Keypoints", "Matches", "Matched photos", "3D tie points"]]
            + [[r["name"] + ("" if r["registered"] else " (not registered)"), _n(r["keypoints"]),
                _n(r["matches"]), _n(r["matched_photos"]), _n(r["tie_points"])] for r in weakest]),
            P("All photos are listed in report.json and report.html.", small)]
    # -- bundle adjustment ------------------------------------------------------
    if g.get("adjusted"):
        story.append(P("Bundle adjustment", h2))
        rpa, ob = g.get("reprojection_px", {}), g.get("observations", {})
        rows = [["Reprojection error RMS / median", f"{_n(rpa.get('rms'), 3)} / {_n(rpa.get('median'), 3)} px"],
                ["Observations used / dropped",
                 f"{_n(ob.get('total', 0) - ob.get('dropped', 0))} / {_n(ob.get('dropped', 0))}"]]
        pr = data.get("precision") or {}
        if pr.get("sigma0") is not None:
            rows.append(["A posteriori sigma0", _n(pr["sigma0"], 3)])
        story.append(table(rows, header=False, col_widths=[70 * mm, width - 70 * mm]))
        rs = g.get("rolling_shutter") or {}
        if rs.get("cameras"):
            story.append(P("Rolling shutter", h3))
            rows = [["Camera", "Readout (ms)", "Correction"]]
            rows += [[c.get("label", ""), _n(c["readout_ms"], 1) if c.get("readout_ms") else "-",
                      P(str(c.get("reason", "")), small)] for c in rs["cameras"]]
            story.append(table(rows, col_widths=[30 * mm, 24 * mm, width - 54 * mm]))
            if rs.get("enabled"):
                story.append(P(shutter_summary(rs), small))
        rig = g.get("rig") or {}
        if rig.get("enabled"):
            story.append(P("Camera rig", h3))
            story.append(P(rig_summary(rig), small))
            rows = [["Camera", "Photos", "Tilt (°)", "Omega, phi, kappa (°)", "Offset X, Y, Z (m)",
                     "Sigma rot. (°)", "Sigma offset (m)"]]
            for r in rig.get("sensors", []):
                sg = r.get("sigma") or {}
                rows.append([r.get("sensor", ""), _n(r.get("photos")), _n(r.get("angle_deg"), 2),
                             ", ".join(_n(v, 3) for v in r.get("rotation_deg", [])),
                             ", ".join(_n(v, 3) for v in r.get("offset_m", [])),
                             ", ".join(_n(v, 3) for v in sg.get("rotation_deg") or []),
                             ", ".join(_n(v, 3) for v in sg.get("offset_m") or [])])
            cw = [18 * mm, 13 * mm, 14 * mm]
            story.append(table(rows, col_widths=cw + [(width - sum(cw)) / 4] * 4))
        if g.get("mtp_residuals"):
            story.append(P("Manual tie points", h3))
            rows = [["Point", "Photos", "Reprojection mean / max (px)", "X", "Y", "Z"]]
            rows += [[r.get("name", ""), _n(r.get("views")), f"{_n(r.get('reproj_px'), 2)} / {_n(r.get('max_px'), 2)}",
                      _n(r.get("x"), 3), _n(r.get("y"), 3), _n(r.get("z"), 3)] for r in g["mtp_residuals"]]
            story.append(table(rows))
        if g.get("intrinsics"):
            story.append(P("Camera calibration", h3))
            hdr = ["Camera", ""] + list(INTR)
            rows = [hdr]
            for c in g["intrinsics"]:
                for tag, label in (("before", "aligned"), ("after", "adjusted"), ("sigma", "sigma")):
                    if not c.get(tag):
                        continue
                    rows.append([c.get("label", "") if tag == "before" else "", label]
                                + [_n(c[tag].get(k), 2 if k in INTR[:4] else 5) for k in INTR])
            cw = [26 * mm, 13 * mm] + [(width - 39 * mm) / len(INTR)] * len(INTR)
            story.append(table(rows, col_widths=cw))
            story.append(P("fx, fy, cx, cy in pixels. Aligned: after the alignment (SfM), the start of the "
                           "adjustment. Sigma is the standard deviation from the adjustment.", small))
            for c in g["intrinsics"]:
                if c.get("high_correlation"):
                    pairs = ", ".join(f"{a} and {b} {r:+.2f}" for a, b, r in c["high_correlation"])
                    story.append(P(f"{c.get('label', '')}: correlation above 0.9 between {pairs}.", warn))
        pp = (data.get("precision") or {}).get("positions") or {}
        if pp.get("mean"):
            story.append(P("Camera position and orientation uncertainty", h3))
            rows = [["", "X (m)", "Y (m)", "Z (m)", "Omega (°)", "Phi (°)", "Kappa (°)"]]
            for tag, label in (("mean", "mean sigma"), ("max", "largest sigma")):
                rows.append([label] + [_n(pp[tag][k], 3) for k in "xyz"]
                            + [_n(pp[tag][k], 4) for k in ("omega", "phi", "kappa")])
            story += [table(rows), P(f"From {pp.get('n')} of {pr.get('poses')} cameras; datum: {pr.get('datum')}.",
                                     small)]
        figure("histogram", "Length of the reprojection error of every tie point observation.")
        for c in (data.get("residuals") or {}).get("cameras", []):
            figure(f"field_{c['camera']}", f"{c.get('label', '')}: mean residual in each part of the image "
                   f"(RMS {_n(c.get('rms'), 2)} px).", 95 * mm)
    # -- georeferencing -----------------------------------------------------------
    story.append(P("Georeferencing", h2))
    g0 = g.get("georef", {})
    method = (g0.get("method", "") + " + bundle adjustment") if g.get("adjusted") else g.get("method", "none")
    story.append(table([["Method", str(method)], ["Coordinate system", crs_line]], header=False,
                       col_widths=[70 * mm, width - 70 * mm]))
    for key, title in (("camera_positions", "Camera positions (inliers)"), ("gcp_stats", "Ground control points"),
                       ("cp_stats", "Check points (independent)")):
        st = g.get(key) or {}
        if st.get("n"):
            story += [P(title, h3), table([["n", "RMSE X", "RMSE Y", "RMSE Z", "RMSE XY", "RMSE XYZ", "Mean Z"],
                                           [str(st["n"])] + [_n(st.get(k)) for k in
                                                             ("rmse_x", "rmse_y", "rmse_z", "rmse_xy", "rmse_xyz",
                                                              "mean_z")]]), P("Metres.", small)]
    for key, title in (("gcp_residuals", "GCP residuals (m)"), ("cp_residuals", "Check point residuals (m)")):
        if g.get(key):
            story += [P(title, h3), table([["Point", "dX", "dY", "dZ", "Images", "Reprojection (px)"]] + [
                [r["name"], _n(r["dx"]), _n(r["dy"]), _n(r["dz"]),
                 str(r.get("views", "")) + ("" if r.get("used", True) else " (not held)"), _n(r.get("reproj_px"), 2)]
                for r in g[key]])]
    if g.get("gcp_not_used"):
        story.append(P("Not held: the GCP had no marks in the adjustment; its residual comes from its marks against "
                       "the adjusted photos and is not in the GCP RMSE.", small))
    figure("control", "GCPs (red) and check points (green): arrows show the horizontal error, grey bars the "
           "vertical error, both enlarged by the same factor.", 130 * mm)
    # -- processing ---------------------------------------------------------------------
    story += [PageBreak(), P("Processing parameters", h2)]
    rows = [["SfM engine", f"{sfm.get('engine', '–')} {sfm.get('mapper', '')}".strip()],
            ["Mean track length", _n(sfm.get("mean_track_length"), 2)]]
    if m.get("dense"):
        rows.append(["Dense points", f"{_n(m['dense'].get('points'))} ({m['dense'].get('engine', '')})"])
    if dsm:
        rows.append(["DSM", f"{dsm.get('cols')} x {dsm.get('rows')} at {_n(dsm.get('resolution_m'), 3)} m"])
        if dsm.get("requested_resolution_m"):
            rows.append(["DSM resolution", f"{_n(dsm['requested_resolution_m'], 3)} m asked for; the area needed a "
                                           "coarser grid"])
    story.append(table(rows, header=False, col_widths=[70 * mm, width - 70 * mm]))
    for gp in data.get("parameters", []):
        story += [KeepTogether([P(gp["title"], h3), kv_table(gp["rows"])])]
    t = data.get("timings", {})
    if t:
        story += [P("Processing time", h3), table([["Stage", "Seconds"]] + [[k, _n(v, 1)] for k, v in t.items()],
                                                  col_widths=[70 * mm, 30 * mm])]
    if data.get("software"):
        story += [P("Software", h3), kv_table(data["software"])]
    sysd = data.get("system", {})
    story.append(P(f"{sysd.get('platform', '')} · Python {sysd.get('python', '')}", small))

    def page(canvas, doc_):
        canvas.saveState()
        canvas.setFont(font, 7)
        canvas.setFillColor(colors.HexColor("#6b7280"))
        canvas.drawString(16 * mm, 10 * mm, f"{data.get('project', '')} · Topolux quality report")
        canvas.drawRightString(A4[0] - 16 * mm, 10 * mm, str(doc_.page))
        canvas.restoreState()

    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    doc.filename = str(tmp)
    doc.build(story, onFirstPage=page, onLaterPages=page)
    os.replace(tmp, path)
    return path


"""Small vector drawings shared by the HTML (SVG) and the PDF report.

A :class:`Canvas` records lines, circles, rectangles, polygons and text in
pixel units with the origin at the top left; :meth:`Canvas.svg` writes inline
SVG and :meth:`Canvas.drawing` a ReportLab drawing with the same content.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape

import numpy as np

GREY = "#9aa3ad"
BLUE = "#2563eb"
RED = "#dc2626"
GREEN = "#16a34a"
INK = "#111827"
MUTED = "#6b7280"
LINE = "#e5e7eb"


@dataclass
class Canvas:
    width: float
    height: float
    label: str = ""
    ops: list = field(default_factory=list)

    def line(self, x1, y1, x2, y2, color=INK, width=1.0):
        self.ops.append(("line", float(x1), float(y1), float(x2), float(y2), color, float(width)))

    def circle(self, x, y, r, fill=INK, opacity=1.0):
        self.ops.append(("circle", float(x), float(y), float(r), fill, float(opacity)))

    def circles(self, x, y, r, fill=INK, opacity=1.0):
        self.ops.append(("circles", np.asarray(x, float), np.asarray(y, float), float(r), fill, float(opacity)))

    def rect(self, x, y, w, h, fill=None, stroke=None):
        self.ops.append(("rect", float(x), float(y), float(w), float(h), fill, stroke))

    def polygon(self, pts, fill=INK):
        self.ops.append(("poly", [(float(a), float(b)) for a, b in pts], fill))

    def text(self, x, y, s, size=11, anchor="start", color=INK):
        self.ops.append(("text", float(x), float(y), str(s), float(size), anchor, color))

    def arrow(self, x1, y1, x2, y2, color=INK, width=1.2, head=4.0):
        self.line(x1, y1, x2, y2, color, width)
        dx, dy = x2 - x1, y2 - y1
        n = float(np.hypot(dx, dy))
        if n < 1e-6:
            return
        ux, uy = dx / n, dy / n
        h = min(head, 0.6 * n)
        self.polygon([(x2, y2), (x2 - h * ux + 0.5 * h * uy, y2 - h * uy - 0.5 * h * ux),
                      (x2 - h * ux - 0.5 * h * uy, y2 - h * uy + 0.5 * h * ux)], color)

    # -- output ------------------------------------------------------------
    def svg(self, css_class: str = "chart") -> str:
        w, h = int(np.ceil(self.width)), int(np.ceil(self.height))
        parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
                 f'class="{css_class}" role="img" aria-label="{escape(self.label)}">']
        for op in self.ops:
            k = op[0]
            if k == "line":
                _, x1, y1, x2, y2, c, sw = op
                parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" '
                             f'stroke-width="{sw:g}"/>')
            elif k == "circle":
                _, x, y, r, c, o = op
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:g}" fill="{c}" fill-opacity="{o:g}"/>')
            elif k == "circles":
                _, xs, ys, r, c, o = op
                parts.append(f'<g fill="{c}" fill-opacity="{o:g}">')
                parts += [f'<circle cx="{a:.1f}" cy="{b:.1f}" r="{r:g}"/>' for a, b in zip(xs, ys)]
                parts.append("</g>")
            elif k == "rect":
                _, x, y, rw, rh, f, s = op
                parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{rw:.1f}" height="{rh:.1f}" '
                             f'fill="{f or "none"}"' + (f' stroke="{s}"' if s else "") + "/>")
            elif k == "poly":
                _, pts, f = op
                d = " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)
                parts.append(f'<polygon points="{d}" fill="{f}"/>')
            elif k == "text":
                _, x, y, s, size, anchor, c = op
                parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size:g}" text-anchor="{anchor}" '
                             f'fill="{c}">{escape(s)}</text>')
        parts.append("</svg>")
        return "".join(parts)

    def drawing(self, max_width: float | None = None, font: str = "Helvetica"):
        """ReportLab ``Drawing`` (y up), scaled down to ``max_width`` points if given."""
        from reportlab.graphics.shapes import Circle, Drawing, Group, Line, Polygon, Rect, String
        from reportlab.lib.colors import HexColor

        s = 1.0 if not max_width or self.width <= max_width else max_width / self.width
        H = self.height
        g = Group()

        def col(c):
            return HexColor(c) if c else None

        for op in self.ops:
            k = op[0]
            if k == "line":
                _, x1, y1, x2, y2, c, sw = op
                g.add(Line(x1, H - y1, x2, H - y2, strokeColor=col(c), strokeWidth=sw))
            elif k in ("circle", "circles"):
                _, xs, ys, r, c, o = op
                for x, y in zip(np.atleast_1d(xs), np.atleast_1d(ys)):
                    g.add(Circle(float(x), H - float(y), r, fillColor=col(c), strokeColor=None, fillOpacity=o))
            elif k == "rect":
                _, x, y, rw, rh, f, st = op
                g.add(Rect(x, H - y - rh, rw, rh, fillColor=col(f), strokeColor=col(st),
                           strokeWidth=0.5 if st else 0))
            elif k == "poly":
                _, pts, f = op
                g.add(Polygon([v for a, b in pts for v in (a, H - b)], fillColor=col(f), strokeColor=None))
            elif k == "text":
                _, x, y, txt, size, anchor, c = op
                g.add(String(x, H - y, txt, fontSize=size, fillColor=col(c), fontName=font,
                             textAnchor={"start": "start", "middle": "middle", "end": "end"}[anchor]))
        g.scale(s, s)
        d = Drawing(self.width * s, self.height * s)
        d.add(g)
        return d


def nice(v: float) -> float:
    """1, 2 or 5 times a power of ten near ``v``."""
    if v <= 0:
        return 1.0
    e = 10 ** np.floor(np.log10(v))
    for m in (1, 2, 5, 10):
        if m * e >= v * 0.7:
            return float(m * e)
    return float(10 * e)


# -- charts --------------------------------------------------------------------


def _plan_transform(xy: np.ndarray, size: float, pad: float = 24):
    lo = np.percentile(xy, 0.5, axis=0)
    hi = np.percentile(xy, 99.5, axis=0)
    span = max(float((hi - lo).max()), 1e-9)
    scale = (size - 2 * pad) / span
    w = (hi[0] - lo[0]) * scale + 2 * pad
    h = (hi[1] - lo[1]) * scale + 2 * pad

    def tr(p):
        p = np.atleast_2d(np.asarray(p, float))
        return pad + (p[:, 0] - lo[0]) * scale, h - pad - (p[:, 1] - lo[1]) * scale

    return tr, w, h, scale, span, pad


def _scale_bar(cv: Canvas, scale: float, span: float, pad: float, unit: str = "m"):
    bar = nice(span / 4)
    blen = bar * scale
    cv.line(pad, cv.height - 8, pad + blen, cv.height - 8, INK, 2)
    cv.text(pad + blen + 6, cv.height - 4, f"{bar:g} {unit}")


def top_view(centers: np.ndarray, points: np.ndarray, control, size: int = 640,
             max_points: int = 4000) -> Canvas | None:
    """Plan view of tie points, camera centres and control points."""
    xy = [a[:, :2] for a in (centers, points) if len(a)]
    if control:
        xy.append(np.array([[c[1], c[2]] for c in control], float))
    if not xy:
        return None
    tr, w, h, scale, span, pad = _plan_transform(np.vstack(xy), size)
    cv = Canvas(w, h, "Plan view of cameras and points")
    if len(points):
        sel = points
        if len(sel) > max_points:
            sel = sel[np.random.default_rng(0).choice(len(sel), max_points, replace=False)]
        cv.circles(*tr(sel), 0.8, GREY, 0.5)
    if len(centers):
        cv.circles(*tr(centers), 2.6, BLUE)
    for name, cx, cy, role in control or []:
        x, y = tr([cx, cy])
        a, b = float(x[0]), float(y[0])
        cv.polygon([(a - 6, b + 5), (a, b - 6), (a + 6, b + 5)], RED if role == "gcp" else GREEN)
        cv.text(a + 8, b + 4, name)
    _scale_bar(cv, scale, span, pad)
    return cv


def histogram(hist: dict, width: int = 520, height: int = 200, unit: str = "px") -> Canvas | None:
    """Bar chart of a histogram from :func:`topolux.report.quality.histogram`."""
    if not hist or not hist.get("counts"):
        return None
    counts = np.asarray(hist["counts"], float)
    edges = np.asarray(hist["edges"], float)
    left, bottom, top, right = 52, 34, 10, 12
    pw, ph = width - left - right, height - bottom - top
    cv = Canvas(width, height, "Histogram of reprojection errors")
    peak = max(counts.max(), 1)
    ymax = nice(peak) if nice(peak) >= peak else peak
    bw = pw / len(counts)
    for i, c in enumerate(counts):
        bh = ph * c / ymax
        cv.rect(left + i * bw + 0.5, top + ph - bh, max(bw - 1, 0.5), bh, BLUE)
    cv.line(left, top + ph, left + pw, top + ph, INK, 1)
    cv.line(left, top, left, top + ph, INK, 1)
    for f in (0.0, 0.5, 1.0):
        y = top + ph * (1 - f)
        cv.text(left - 6, y + 4, f"{int(round(ymax * f)):,}".replace(",", " "), 10, "end", MUTED)
    step = max(1, len(edges) // 5)
    for i in range(0, len(edges), step):
        cv.text(left + i * bw, top + ph + 14, f"{edges[i]:.2g}", 10, "middle", MUTED)
    cv.text(left + pw / 2, height - 4, f"reprojection error ({unit})", 10, "middle", MUTED)
    return cv


def residual_field(grid: dict, size: int = 300) -> Canvas | None:
    """Mean residual vectors on the sensor, enlarged so the longest is most of a cell."""
    vecs = [(r, c, v) for r, row in enumerate(grid.get("mean", [])) for c, v in enumerate(row) if v]
    if not vecs:
        return None
    cols, rows = grid["cols"], grid["rows"]
    aspect = grid["height"] / grid["width"]
    w = size
    h = size * aspect
    cw, ch = w / cols, h / rows
    longest = max(np.hypot(*v) for _, _, v in vecs)
    gain = 0.45 * min(cw, ch) / max(longest, 1e-9)
    cv = Canvas(w + 2, h + 22, "Mean reprojection residuals on the image")
    cv.rect(1, 1, w, h, None, MUTED)
    for c in range(1, cols):
        cv.line(1 + c * cw, 1, 1 + c * cw, 1 + h, LINE, 0.5)
    for r in range(1, rows):
        cv.line(1, 1 + r * ch, 1 + w, 1 + r * ch, LINE, 0.5)
    for r, c, (dx, dy) in vecs:
        x0, y0 = 1 + (c + 0.5) * cw, 1 + (r + 0.5) * ch
        cv.arrow(x0, y0, x0 + dx * gain, y0 + dy * gain, RED)
    cv.text(1, h + 16, f"longest {longest:.2f} px, drawn {gain * longest:.0f} px", 10, "start", MUTED)
    return cv


def control_vectors(rows: list[dict], size: int = 520) -> Canvas | None:
    """GCP and check point residuals as arrows in plan (XY) and bars (Z)."""
    pts = [r for r in rows if r.get("x") is not None]
    if not pts:
        return None
    xy = np.array([[r["x"], r["y"]] for r in pts])
    if len(xy) == 1:
        xy = np.vstack([xy, xy + 1.0])
    tr, w, h, scale, span, pad = _plan_transform(xy, size, pad=40)
    longest = max(max(np.hypot(r["dx"], r["dy"]), abs(r["dz"])) for r in pts)
    gain = 0.08 * size / max(longest, 1e-9)
    cv = Canvas(w, h + 18, "Control point residuals")
    for r in pts:
        x, y = (float(v[0]) for v in tr([r["x"], r["y"]]))
        color = RED if r.get("role") == "gcp" else GREEN
        cv.circle(x, y, 2.5, color)
        cv.arrow(x, y, x + r["dx"] * gain, y - r["dy"] * gain, color, 1.4)
        cv.line(x + 10, y, x + 10, y - r["dz"] * gain, MUTED, 3)
        cv.text(x + 14, y + 12, r["name"], 10, "start", INK)
    bar = nice(longest)
    cv.line(pad, h + 10, pad + bar * gain, h + 10, INK, 2)
    cv.text(pad + bar * gain + 6, h + 14, f"{bar * 100:g} cm residual (positions to scale {nice(span / 4):g} m)", 10)
    return cv

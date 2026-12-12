"""Inline SVG drawings for the report."""

from __future__ import annotations

from html import escape

import numpy as np


def top_view_svg(centers: np.ndarray, points: np.ndarray, control, unregistered: int = 0,
                 size: int = 640, max_points: int = 4000) -> str:
    """Plan view of tie points, camera centres and control points."""
    xy = [a[:, :2] for a in (centers, points) if len(a)]
    if control:
        xy.append(np.array([[c[1], c[2]] for c in control], float))
    if not xy:
        return ""
    allxy = np.vstack(xy)
    lo = np.percentile(allxy, 0.5, axis=0)
    hi = np.percentile(allxy, 99.5, axis=0)
    span = max(float((hi - lo).max()), 1e-9)
    pad = 24
    scale = (size - 2 * pad) / span
    w = int((hi[0] - lo[0]) * scale) + 2 * pad
    h = int((hi[1] - lo[1]) * scale) + 2 * pad

    def tr(p):
        return pad + (p[:, 0] - lo[0]) * scale, h - pad - (p[:, 1] - lo[1]) * scale

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
             'class="topview" role="img" aria-label="Plan view of cameras and points">']
    if len(points):
        sel = points
        if len(sel) > max_points:
            sel = sel[np.random.default_rng(0).choice(len(sel), max_points, replace=False)]
        x, y = tr(sel)
        parts.append('<g fill="#9aa3ad" fill-opacity="0.5">')
        parts += [f'<circle cx="{a:.1f}" cy="{b:.1f}" r="0.8"/>' for a, b in zip(x, y)]
        parts.append("</g>")
    if len(centers):
        x, y = tr(centers)
        parts.append('<g fill="#2563eb">')
        parts += [f'<circle cx="{a:.1f}" cy="{b:.1f}" r="2.6"/>' for a, b in zip(x, y)]
        parts.append("</g>")
    for name, cx, cy, role in control or []:
        x, y = tr(np.array([[cx, cy]]))
        color = "#dc2626" if role == "gcp" else "#16a34a"
        a, b = float(x[0]), float(y[0])
        parts.append(f'<g><path d="M{a - 6:.1f} {b + 5:.1f} L{a:.1f} {b - 6:.1f} L{a + 6:.1f} {b + 5:.1f} Z" '
                     f'fill="{color}"/><text x="{a + 8:.1f}" y="{b + 4:.1f}" font-size="11">{escape(name)}</text></g>')
    bar = _nice(span / 4)
    blen = bar * scale
    parts.append(f'<g stroke="#111" stroke-width="2"><line x1="{pad}" y1="{h - 8}" x2="{pad + blen:.1f}" '
                 f'y2="{h - 8}"/></g><text x="{pad + blen + 6:.1f}" y="{h - 4}" font-size="11">{bar:g} m</text>')
    parts.append("</svg>")
    return "".join(parts)


def _nice(v: float) -> float:
    if v <= 0:
        return 1.0
    e = 10 ** np.floor(np.log10(v))
    for m in (1, 2, 5, 10):
        if m * e >= v * 0.7:
            return float(m * e)
    return float(10 * e)

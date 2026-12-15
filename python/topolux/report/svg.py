"""Inline SVG drawings for the report (see :mod:`topolux.report.charts`)."""

from __future__ import annotations

import numpy as np

from topolux.report.charts import nice as _nice  # noqa: F401  (kept for older imports)
from topolux.report.charts import top_view


def top_view_svg(centers: np.ndarray, points: np.ndarray, control, unregistered: int = 0,
                 size: int = 640, max_points: int = 4000) -> str:
    """Plan view of tie points, camera centres and control points."""
    cv = top_view(centers, points, control, size, max_points)
    return cv.svg("topview") if cv is not None else ""

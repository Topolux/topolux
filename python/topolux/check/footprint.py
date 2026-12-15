"""Ground footprints of photos from their GPS position, height and gimbal angles.

Before any processing, a photo's footprint is estimated by intersecting the
rays through its border with flat ground at the take-off height. Positions go
to a local east-north frame around the block centre; over a few kilometres
its scale error is well below 0.1 %, far less than the GPS error.
"""

from __future__ import annotations

import math

import numpy as np

EARTH_RADIUS = 6_378_137.0
EDGE_POINTS = 6  # points per image edge (footprints of tilted photos are not rectangles)
MAX_RANGE = 4.0  # rays are cut at this many flight heights from the camera


def local_en(lat, lon, lat0: float | None = None, lon0: float | None = None) -> np.ndarray:
    """(east, north) in metres from (lat0, lon0) (the mean by default)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    lat0 = float(np.mean(lat)) if lat0 is None else lat0
    lon0 = float(np.mean(lon)) if lon0 is None else lon0
    e = np.radians(lon - lon0) * EARTH_RADIUS * math.cos(math.radians(lat0))
    n = np.radians(lat - lat0) * EARTH_RADIUS
    return np.stack([e, n], axis=-1)


def camera_axes(yaw: float, pitch: float, roll: float = 0.0) -> np.ndarray:
    """Columns: image right, image down and view direction in (east, north, up).

    Gimbal angles as drones store them: yaw is the heading of the image top,
    clockwise from north; pitch is -90 for a nadir photo and 0 for a level
    one; roll turns the image about the view direction (positive: clockwise
    as seen from behind the camera).
    """
    t, r = math.radians(pitch), math.radians(roll)
    right = np.array([1.0, 0.0, 0.0])
    fwd = np.array([0.0, math.cos(t), math.sin(t)])
    up = np.array([0.0, -math.sin(t), math.cos(t)])
    right, up = math.cos(r) * right - math.sin(r) * up, math.sin(r) * right + math.cos(r) * up
    p = math.radians(yaw)
    rot = np.array([[math.cos(p), math.sin(p), 0.0], [-math.sin(p), math.cos(p), 0.0], [0.0, 0.0, 1.0]])
    return rot @ np.stack([right, -up, fwd], axis=1)


def border_pixels(width: int, height: int, per_edge: int = EDGE_POINTS) -> np.ndarray:
    """Points along the image border, clockwise from the top left corner."""
    s = np.linspace(0.0, 1.0, per_edge, endpoint=False)
    top = np.stack([s * width, np.zeros_like(s)], 1)
    right = np.stack([np.full_like(s, width), s * height], 1)
    bottom = np.stack([width - s * width, np.full_like(s, height)], 1)
    left = np.stack([np.zeros_like(s), height - s * height], 1)
    return np.concatenate([top, right, bottom, left])


def footprint(center_en, height: float, width: int, img_height: int, focal_px: float,
              yaw: float, pitch: float = -90.0, roll: float = 0.0) -> np.ndarray | None:
    """Footprint polygon (east, north) of a photo taken ``height`` metres above flat ground.

    Rays that do not reach the ground within MAX_RANGE flight heights are cut
    there. None when the camera looks too close to the horizon for a footprint.
    """
    if height <= 0 or focal_px <= 0:
        return None
    axes = camera_axes(yaw, pitch, roll)
    uv = border_pixels(width, img_height)
    rays = np.stack([(uv[:, 0] - width / 2) / focal_px, (uv[:, 1] - img_height / 2) / focal_px,
                     np.ones(len(uv))], 1) @ axes.T
    down = -rays[:, 2]
    if np.count_nonzero(down > 1e-6) < len(rays) // 2:
        return None
    horiz = np.hypot(rays[:, 0], rays[:, 1])
    t_ground = np.where(down > 1e-6, height / np.maximum(down, 1e-12), np.inf)
    t_max = MAX_RANGE * height / np.maximum(horiz, 1e-12)
    t = np.minimum(t_ground, t_max)
    return np.asarray(center_en, float)[None, :2] + rays[:, :2] * t[:, None]


def polygon_area(p: np.ndarray) -> float:
    if p is None or len(p) < 3:
        return 0.0
    q = p - p[0]
    return 0.5 * abs(float(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1))))


def _ccw(p: np.ndarray) -> np.ndarray:
    q = p - p[0]
    s = float(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1)))
    return p if s >= 0 else p[::-1]


def clip_convex(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Intersection of a polygon with a convex polygon (Sutherland-Hodgman)."""
    out = _ccw(np.asarray(subject, float))
    c = _ccw(np.asarray(clip, float))
    for i in range(len(c)):
        if len(out) == 0:
            break
        a, b = c[i], c[(i + 1) % len(c)]
        ab = b - a
        side = ab[0] * (out[:, 1] - a[1]) - ab[1] * (out[:, 0] - a[0])  # >= 0: inside (left of a->b)
        nxt = np.roll(out, -1, axis=0)
        s_next = np.roll(side, -1)
        pts = []
        for k in range(len(out)):
            if side[k] >= 0:
                pts.append(out[k])
            if (side[k] >= 0) != (s_next[k] >= 0):
                f = side[k] / (side[k] - s_next[k])
                pts.append(out[k] + f * (nxt[k] - out[k]))
        out = np.array(pts) if pts else np.empty((0, 2))
    return out


def overlap_fraction(a: np.ndarray, b: np.ndarray) -> float:
    """Share of footprint ``a`` that footprint ``b`` also covers (footprints are convex)."""
    area = polygon_area(a)
    if area <= 0:
        return 0.0
    return polygon_area(clip_convex(a, b)) / area


def flight_lines(en: np.ndarray, max_turn_deg: float = 40.0) -> np.ndarray:
    """Line number of each photo (in capture order): a new line starts where the course turns.

    Steps between photos are grouped while their course stays within
    ``max_turn_deg`` of the group's first step. A lone step between two lines
    (the move over to the next line) forms no line of its own: each photo
    joins the longer of the groups of the steps before and after it.
    """
    n = len(en)
    if n < 3:
        return np.zeros(n, int)
    d = np.diff(en, axis=0)
    step = np.hypot(d[:, 0], d[:, 1])
    moving = step > 0.2 * max(float(np.median(step)), 1e-9)
    course = np.degrees(np.arctan2(d[:, 0], d[:, 1]))
    seg = np.zeros(n - 1, int)
    cur, ref = 0, None
    for k in range(n - 1):
        if moving[k]:
            if ref is not None and abs((course[k] - ref + 180.0) % 360.0 - 180.0) > max_turn_deg:
                cur += 1
                ref = None
            if ref is None:
                ref = course[k]
        seg[k] = cur
    size = np.bincount(seg)
    lines = np.empty(n, int)
    for k in range(n):
        cand = [s for s in ((seg[k - 1],) if k > 0 else ()) + ((seg[k],) if k < n - 1 else ())]
        lines[k] = max(cand, key=lambda s: size[s])  # ties: the step before (first in the list)
    _, lines = np.unique(lines, return_inverse=True)
    return lines


def coverage_grid(footprints: list, cell: float, max_cells: int = 4_000_000):
    """Number of footprints over each cell, the grid origin (west, north) and the cell size."""
    from topolux import accel

    polys = [p for p in footprints if p is not None and len(p) >= 3]
    if not polys:
        return np.zeros((0, 0), np.uint16), (0.0, 0.0), cell
    allp = np.concatenate(polys)
    x0, y1 = float(allp[:, 0].min()), float(allp[:, 1].max())
    w, h = float(allp[:, 0].max()) - x0, y1 - float(allp[:, 1].min())
    if (w / cell) * (h / cell) > max_cells:
        cell = math.sqrt(w * h / max_cells)
    ncols, nrows = max(1, math.ceil(w / cell)), max(1, math.ceil(h / cell))
    count = np.zeros((nrows, ncols), np.uint16)
    for p in polys:
        c0 = max(0, int((p[:, 0].min() - x0) / cell))
        c1 = min(ncols, int(math.ceil((p[:, 0].max() - x0) / cell)) + 1)
        r0 = max(0, int((y1 - p[:, 1].max()) / cell))
        r1 = min(nrows, int(math.ceil((y1 - p[:, 1].min()) / cell)) + 1)
        if c1 <= c0 or r1 <= r0:
            continue
        m = accel.polygon_mask(p, [0, len(p)], x0 + c0 * cell, y1 - r0 * cell, cell, r1 - r0, c1 - c0)
        count[r0:r1, c0:c1] += m.astype(np.uint16)
    return count, (x0, y1), cell


def holes(count: np.ndarray) -> np.ndarray:
    """Cells seen by no photo that are enclosed by covered cells (gaps inside the block)."""
    import cv2

    if count.size == 0:
        return np.zeros(count.shape, bool)
    free = np.pad((count == 0).astype(np.uint8), 1, constant_values=1)
    mask = np.zeros((free.shape[0] + 2, free.shape[1] + 2), np.uint8)
    cv2.floodFill(free, mask, (0, 0), 2)
    return free[1:-1, 1:-1] == 1

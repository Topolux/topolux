"""Measures for the quality report computed from the final model.

* overlap map: how many registered photos see each spot of the surface,
  from the DSM with the visibility test of the orthomosaic kernel (or, without
  a DSM, from the photos that measured the tie points in each cell)
* per photo: keypoints, verified matches and 3D tie points
* reprojection residuals: histogram and mean residual vectors on the sensor
"""

from __future__ import annotations

import logging
import math
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from topolux import accel
from topolux.core.camera import project
from topolux.core.model import Reconstruction
from topolux.raster.grid import GridSpec

log = logging.getLogger(__name__)

GOOD_OVERLAP = 5      # Pix4D-style "good": five or more photos over a spot
OVERLAP_CELLS = 200   # cells across the longer side when the cell size is automatic
MAX_OVERLAP_CELLS = 600 * 600
COUNT_COLOURS = ((1, (215, 48, 39, 255)), (2, (244, 140, 60, 255)), (3, (240, 200, 60, 255)),
                 (4, (240, 200, 60, 255)))
GOOD_COLOUR = (60, 160, 80, 255)
_PAIR_BASE = 2147483647  # COLMAP pair_id = id1 * base + id2


# -- overlap ------------------------------------------------------------------


def overlap_cell(spec: GridSpec, cell: float = 0.0) -> float:
    """Cell size: ``cell`` if set, else about 200 cells across, never finer than the DSM."""
    if cell and cell > 0:
        return max(float(cell), spec.res)
    extent = max(spec.ncols, spec.nrows) * spec.res
    c = max(extent / OVERLAP_CELLS, spec.res)
    while (extent / c) ** 2 > MAX_OVERLAP_CELLS:
        c *= 1.25
    return c


def overlap_counts(recon: Reconstruction, dsm: np.ndarray, dsm_spec: GridSpec, cell: float = 0.0,
                   max_image_px: int = 256) -> tuple[np.ndarray, GridSpec]:
    """Number of registered photos that see each cell of the surface.

    Every photo is projected onto a coarse copy of the DSM with the
    orthomosaic kernel (depth-buffer visibility, no edge margin) and a flat
    stand-in image, so the blending weight of each cell is one per photo.
    Cells without height are -1.
    """
    res = overlap_cell(dsm_spec, cell)
    spec = dsm_spec if res == dsm_spec.res else GridSpec.from_bounds(
        dsm_spec.x_left, dsm_spec.y_top - dsm_spec.nrows * dsm_spec.res,
        dsm_spec.x_left + dsm_spec.ncols * dsm_spec.res, dsm_spec.y_top, res)
    from topolux.raster.tiles import resample_window

    height = resample_window(dsm, dsm_spec, spec) if spec is not dsm_spec else np.asarray(dsm, np.float32)
    height = np.ascontiguousarray(height, dtype=np.float32)
    best = np.full(height.shape, np.inf, np.float32)
    wsum = np.zeros(height.shape, np.float32)
    acc = np.zeros(height.shape + (1,), np.float32)
    finite = height[np.isfinite(height)]
    ground = float(np.median(finite)) if len(finite) else 0.0
    for iid in recon.registered_ids:
        pose = recon.poses[iid]
        cam = recon.cameras[recon.images[iid].camera_id]
        brown = cam.brown.copy()
        # a stand-in image whose pixels are about one cell on the ground
        depth = max(abs(float(pose.center[2]) - ground), 1e-3)
        f = 0.5 * (brown[0] + brown[1])
        s = min(1.0, max(16.0 / cam.width, depth / (res * f)), max_image_px / max(cam.width, cam.height))
        w, h = max(2, round(cam.width * s)), max(2, round(cam.height * s))
        brown[[0, 2]] *= w / cam.width
        brown[[1, 3]] *= h / cam.height
        img = np.ones((h, w, 1), np.uint8)
        accel.ortho_accumulate(height, spec.x_left, spec.y_top, res, brown, pose.R, pose.t, img, best, wsum, acc,
                               edge_margin=0.0, blend=1e9, visibility=True, buffer_scale=1.0,
                               occlusion_tol=max(1.0, 3.0 * res), motion=pose.motion, readout=pose.readout)
    count = np.rint(wsum).astype(np.int16)
    count[~np.isfinite(height)] = -1
    return count, spec


def track_counts(recon: Reconstruction, cell: float = 0.0) -> tuple[np.ndarray, GridSpec] | None:
    """Without a surface: median number of photos per tie point in each plan-view cell."""
    if len(recon.points) == 0:
        return None
    xy = recon.points[:, :2]
    lo = np.percentile(xy, 0.5, axis=0)
    hi = np.percentile(xy, 99.5, axis=0)
    extent = float(max(hi - lo))
    if extent <= 0:
        return None
    res = cell if cell and cell > 0 else extent / 100
    spec = GridSpec.from_bounds(lo[0], lo[1], hi[0], hi[1], res)
    tracks = recon.track_lengths()
    col = np.floor((xy[:, 0] - spec.x_left) / res).astype(int)
    row = np.floor((spec.y_top - xy[:, 1]) / res).astype(int)
    ok = (col >= 0) & (col < spec.ncols) & (row >= 0) & (row < spec.nrows)
    count = np.full((spec.nrows, spec.ncols), -1, np.int16)
    key = row[ok] * spec.ncols + col[ok]
    order = np.argsort(key, kind="stable")
    k, t = key[order], tracks[ok][order]
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]]) if len(k) else np.zeros(0, int)
    for a, b in zip(starts, np.r_[starts[1:], len(k)]):
        count.flat[k[a]] = int(np.median(t[a:b]))
    return count, spec


def overlap_stats(count: np.ndarray) -> dict:
    v = count[count >= 0]
    if v.size == 0:
        return {}
    return {"median": float(np.median(v)), "mean": float(v.mean()),
            "good_fraction": float(np.mean(v >= GOOD_OVERLAP)), "one_fraction": float(np.mean(v == 1)),
            "none_fraction": float(np.mean(v == 0)), "cells": int(v.size)}


def count_rgba(count: np.ndarray, max_size: int = 900) -> np.ndarray:
    """Red 1, orange 2, yellow 3 or 4, green 5 or more photos; 0 grey, no surface transparent."""
    k = max(1, int(math.ceil(max(count.shape) / max_size)))
    c = count[::k, ::k]
    rgba = np.zeros(c.shape + (4,), np.uint8)
    rgba[c == 0] = (150, 150, 150, 255)
    for n, col in COUNT_COLOURS:
        rgba[c == n] = col
    rgba[c >= GOOD_OVERLAP] = GOOD_COLOUR
    return rgba


def write_png(rgba: np.ndarray, path: Path, scale_to: int = 640) -> Path:
    from PIL import Image

    im = Image.fromarray(rgba, "RGBA")
    f = max(1, scale_to // max(im.size))
    if f > 1:
        im = im.resize((im.width * f, im.height * f), Image.NEAREST)
    im.save(path)
    return Path(path)


# -- photos -------------------------------------------------------------------


def colmap_matches(db: Path) -> dict[str, dict]:
    """Keypoints and verified matches per photo name from a COLMAP database (empty if unreadable)."""
    if not Path(db).is_file():
        return {}
    try:
        with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as con:
            names = dict(con.execute("SELECT image_id, name FROM images").fetchall())
            kp = dict(con.execute("SELECT image_id, rows FROM keypoints").fetchall())
            pairs = con.execute("SELECT pair_id, rows FROM two_view_geometries WHERE rows > 0").fetchall()
    except sqlite3.Error as e:
        log.debug("cannot read %s: %s", db, e)
        return {}
    matches: dict[int, int] = {}
    partners: dict[int, int] = {}
    for pid, n in pairs:
        b = pid % _PAIR_BASE
        a = (pid - b) // _PAIR_BASE
        for i in (a, b):
            matches[i] = matches.get(i, 0) + int(n)
            partners[i] = partners.get(i, 0) + 1
    return {name: {"keypoints": int(kp.get(i, 0)), "matches": matches.get(i, 0), "matched_photos": partners.get(i, 0)}
            for i, name in names.items()}


def photo_stats(recon: Reconstruction, db: Path | None = None) -> list[dict]:
    """One row per photo: keypoints, verified matches, 3D tie points, registered."""
    from_db = colmap_matches(db) if db is not None else {}
    rows = []
    for iid, im in sorted(recon.images.items(), key=lambda kv: kv[1].name):
        obs = recon.observations.get(iid)
        d = from_db.get(im.name, {})
        kp = d.get("keypoints", len(obs.xy) if obs is not None else 0)
        rows.append({"name": im.name, "registered": iid in recon.poses, "keypoints": int(kp),
                     "matches": d.get("matches"), "matched_photos": d.get("matched_photos"),
                     "tie_points": int(np.sum(obs.point_ids >= 0)) if obs is not None else 0})
    return rows


def photo_summary(rows: list[dict]) -> dict:
    reg = [r for r in rows if r["registered"]]
    if not reg:
        return {}
    out = {"keypoints_median": float(np.median([r["keypoints"] for r in rows])),
           "tie_points_median": float(np.median([r["tie_points"] for r in reg]))}
    m = [r["matches"] for r in reg if r["matches"] is not None]
    if m:
        out["matches_median"] = float(np.median(m))
    return out


# -- residuals ----------------------------------------------------------------


def residuals(recon: Reconstruction) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Per camera: observed pixel positions (n, 2) and residuals projected minus observed (n, 2)."""
    out: dict[int, list] = {}
    for iid, obs in recon.observations.items():
        pose = recon.poses.get(iid)
        if pose is None:
            continue
        m = obs.point_ids >= 0
        if not m.any():
            continue
        idx = recon.point_index(obs.point_ids[m])
        ok = idx >= 0
        if not ok.any():
            continue
        cid = recon.images[iid].camera_id
        uv, _ = project(recon.points[idx[ok]], pose.R, pose.t, recon.cameras[cid].brown)
        xy = obs.xy[m][ok]
        good = np.all(np.isfinite(uv), axis=1)
        out.setdefault(cid, []).append((xy[good], (uv - xy)[good]))
    return {c: (np.concatenate([a for a, _ in v]), np.concatenate([b for _, b in v])) for c, v in out.items()}


def histogram(norms: np.ndarray, top: float | None = None, bins: int = 20) -> dict:
    v = np.asarray(norms, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {}
    top = top or max(float(np.percentile(v, 99)), 1e-3)
    edges = np.linspace(0.0, top, bins + 1)
    counts, _ = np.histogram(v[v <= top], bins=edges)  # values above the top are counted in "above"
    return {"edges": [round(float(e), 4) for e in edges], "counts": [int(c) for c in counts],
            "above": int(np.sum(v > top))}


def residual_grid(xy: np.ndarray, d: np.ndarray, width: int, height: int, cols: int = 8, rows: int = 6,
                  min_count: int = 5) -> dict:
    """Mean residual vector in each sensor cell (cells with fewer than ``min_count`` are null)."""
    c = np.clip((xy[:, 0] / width * cols).astype(int), 0, cols - 1)
    r = np.clip((xy[:, 1] / height * rows).astype(int), 0, rows - 1)
    k = r * cols + c
    n = np.bincount(k, minlength=rows * cols)
    sx = np.bincount(k, weights=d[:, 0], minlength=rows * cols)
    sy = np.bincount(k, weights=d[:, 1], minlength=rows * cols)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my = sx / n, sy / n
    vec = [[None if n[i] < min_count else [round(float(mx[i]), 4), round(float(my[i]), 4)]
            for i in range(rr * cols, (rr + 1) * cols)] for rr in range(rows)]
    return {"cols": cols, "rows": rows, "mean": vec, "counts": n.reshape(rows, cols).tolist()}


def residual_report(recon: Reconstruction) -> dict:
    """Histogram of all residual lengths and per camera the residual grid."""
    per_cam = residuals(recon)
    if not per_cam:
        return {}
    allnorm = np.concatenate([np.linalg.norm(d, axis=1) for _, d in per_cam.values()])
    out = {"histogram": histogram(allnorm), "cameras": []}
    for cid, (xy, d) in sorted(per_cam.items()):
        cam = recon.cameras[cid]
        g = residual_grid(xy, d, cam.width, cam.height)
        g.update(camera=cid, label=cam.label, width=cam.width, height=cam.height,
                 rms=float(np.sqrt(np.mean(np.sum(d * d, axis=1)))))
        out["cameras"].append(g)
    return out

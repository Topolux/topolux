"""Separate models of one project: what each holds, and joining them into the main model.

The matching can leave photos in more than one model, for example photos taken
from the air and from the ground, inside and outside a building, or two flights
with little overlap. The SfM step keeps every model. Before georeferencing,
each further model is joined to the main one when it can be placed in the
main model's frame:

* by points marked in both models (control points, check points or manual tie
  points, at least 3 of them, each in two or more photos of each model), or
* by placing both models in the project's CRS on their own: by their camera
  positions or by control points with coordinates measured in their photos
  (at least 3).

A joined model's photos, cameras and tie points are added to the main model;
the adjustment then refines them together. A model that cannot be placed is
reported, with its photos, and left out.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from topolux.core.model import ControlSet, Observations, Reconstruction
from topolux.georef.helmert import Similarity, umeyama
from topolux.georef.triangulate import triangulate_control

log = logging.getLogger(__name__)

MIN_SHARED = 3
# largest RMS of the shared points after the fit, as a share of their spread
MAX_RELATIVE_RMS = 0.02


@dataclass
class JoinResult:
    recon: Reconstruction
    joined: list[dict] = field(default_factory=list)  # one entry per further model
    left_out: list[str] = field(default_factory=list)  # photos of models that could not be placed


def folder_of(name: str) -> str:
    """The folder part of a photo name (``flight2/sub/a.jpg`` -> ``flight2/sub``; ``a.jpg`` -> ``.``)."""
    return name.rsplit("/", 1)[0] if "/" in name else "."


def describe(recon: Reconstruction) -> dict:
    """Number of photos and tie points of a model, and its photos per folder."""
    names = sorted(recon.images[i].name for i in recon.poses)
    return {"images": len(names), "points": int(len(recon.points)),
            "folders": dict(sorted(Counter(folder_of(n) for n in names).items())), "names": names}


def _inverse(T: Similarity) -> Similarity:
    Rt = T.R.T
    return Similarity(1.0 / T.s, Rt, -(Rt @ T.t) / T.s)


def _fit(src: np.ndarray, dst: np.ndarray) -> tuple[Similarity, float] | None:
    """Similarity src -> dst and the RMS of the fit relative to the spread of ``dst`` (None if degenerate)."""
    if len(src) < MIN_SHARED:
        return None
    spread = float(np.sqrt(((dst - dst.mean(axis=0)) ** 2).sum(axis=1).mean()))
    if spread <= 0 or not np.isfinite(spread):
        return None
    # three points on a line do not fix a rotation
    sv = np.linalg.svd(dst - dst.mean(axis=0), compute_uv=False)
    if len(sv) < 2 or sv[1] < 1e-3 * sv[0]:
        return None
    T = umeyama(src, dst)
    rms = float(np.sqrt(((T.apply(src) - dst) ** 2).sum(axis=1).mean()))
    return T, rms / spread


def by_shared_points(main: Reconstruction, other: Reconstruction, marks: ControlSet | None):
    """Transform from ``other`` to ``main`` by points marked in both, or None, and the names used."""
    if marks is None or not marks.points:
        return None, []
    a = triangulate_control(main, marks)
    b = triangulate_control(other, marks)
    common = sorted(set(a) & set(b))
    if len(common) < MIN_SHARED:
        return None, common
    fit = _fit(np.array([b[n][0] for n in common]), np.array([a[n][0] for n in common]))
    if fit is None:
        return None, common
    T, rel = fit
    if rel > MAX_RELATIVE_RMS:
        log.warning("points %s do not agree between the models (%.1f %% of their spread)", ", ".join(common),
                    100 * rel)
        return None, common
    return T, common


def by_own_georeference(main_res, other: Reconstruction, georef):
    """Transform from ``other`` to the main model's frame, both placed in the CRS on their own.

    ``main_res`` is the georeference result of the main model and ``georef(recon, target)`` places
    a model in ``target`` (a :class:`topolux.georef.solve.GeorefResult`, or raises ValueError)."""
    if main_res is None or main_res.method == "none" or not main_res.frame.is_georeferenced:
        return None, "none"
    try:
        res = georef(other, main_res.frame.crs)
    except ValueError as exc:
        log.info("further model not placed on its own: %s", exc)
        return None, "none"
    if res.method == "none" or res.frame.crs != main_res.frame.crs:
        return None, res.method
    ids = [i for i in other.registered_ids if i in res.recon.poses]
    if len(ids) < MIN_SHARED:
        return None, res.method
    # camera centres and tie points: centres alone are often on a line (photos along a wall)
    src = [other.centers(ids)]
    true = [res.recon.centers(ids)]
    common, a, b = np.intersect1d(other.point_ids, res.recon.point_ids, return_indices=True)
    if len(common):
        pick = np.linspace(0, len(common) - 1, min(len(common), 5000)).astype(np.int64)
        src.append(other.points[a[pick]])
        true.append(res.recon.points[b[pick]])
    src = np.concatenate(src)
    stored = np.concatenate(true) + np.asarray(res.frame.offset, float) - np.asarray(main_res.frame.offset, float)
    T = umeyama(src, _inverse(main_res.transform).apply(stored))
    return T, res.method


def merge_into(main: Reconstruction, other: Reconstruction, T: Similarity) -> Reconstruction:
    """``main`` with the photos and tie points of ``other`` (moved by ``T``) that it does not hold yet."""
    moved = other.transform(T.s, T.R, T.t, main.frame)
    new_ids = [i for i in moved.poses if i not in main.poses]
    first = max(int(main.point_ids.max()) + 1 if len(main.point_ids) else 0, 0)
    lo = int(moved.point_ids.min()) if len(moved.point_ids) else 0
    shift = first - min(lo, 0)
    cameras = dict(main.cameras)
    for i in new_ids:
        cid = moved.images[i].camera_id
        cameras.setdefault(cid, moved.cameras[cid])
    images = dict(main.images)
    poses = dict(main.poses)
    obs = dict(main.observations)
    for i in new_ids:
        images[i] = moved.images[i]
        poses[i] = moved.poses[i]
        if i in moved.observations:
            o = moved.observations[i]
            pid = np.where(o.point_ids >= 0, o.point_ids + shift, -1)
            obs[i] = Observations(o.xy, pid)
    return Reconstruction(
        cameras, images, poses,
        np.concatenate([main.point_ids, moved.point_ids + shift]).astype(np.int64),
        np.concatenate([main.points, moved.points]) if len(moved.points) else main.points,
        np.concatenate([main.colors, moved.colors]) if len(moved.colors) else main.colors,
        np.concatenate([main.errors, moved.errors]) if len(moved.errors) else main.errors,
        obs, main.frame,
    )


def join_models(main: Reconstruction, others: list[Reconstruction], marks: ControlSet | None = None,
                main_georef=None, georef=None) -> JoinResult:
    """Join ``others`` into ``main`` where they can be placed (see the module text).

    ``marks`` are the control, check and manual tie points with their photo marks;
    ``main_georef`` and ``georef`` place models in the CRS (see :func:`by_own_georeference`).
    Models are tried largest first, and again after each join, since a model joined by its
    camera positions can carry the marks that place another."""
    todo = sorted(range(len(others)), key=lambda k: -len(others[k].poses))
    out = JoinResult(main)
    entries = {k: {"model": k + 1, **{x: v for x, v in describe(others[k]).items() if x != "names"}}
               for k in todo}
    progress = True
    while todo and progress:
        progress = False
        for k in list(todo):
            other = others[k]
            T, used = by_shared_points(out.recon, other, marks)
            how = "shared points" if T is not None else None
            if T is None and georef is not None:
                T, method = by_own_georeference(main_georef, other, georef)
                how = f"own georeference ({method})" if T is not None else None
            if T is None:
                entries[k]["shared_points"] = used
                continue
            out.recon = merge_into(out.recon, other, T)
            entries[k].update({"joined": True, "by": how, "shared_points": used})
            log.info("model %d (%d photos) joined to the main model by %s", k + 1, len(other.poses), how)
            todo.remove(k)
            progress = True
    for k in todo:
        entries[k]["joined"] = False
        names = describe(others[k])["names"]
        out.left_out += names
        log.warning("model %d (%d photos in %s) could not be joined: mark at least %d points in its photos "
                    "and in the main model, or at least %d control points with coordinates",
                    k + 1, len(names), ", ".join(entries[k]["folders"]), MIN_SHARED, MIN_SHARED)
    out.joined = [entries[k] for k in sorted(entries)]
    return out

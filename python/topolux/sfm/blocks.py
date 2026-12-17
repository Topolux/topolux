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

The parts of one block that was aligned part by part (:mod:`topolux.sfm.parts`)
are joined earlier, in the SfM step, by the photos they share
(:func:`join_parts`).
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


# --------------------------------------------------------------------------
# parts of one block, aligned one after another and joined by the photos they share

MIN_SHARED_PHOTOS = 3
# largest RMS of the shared photos' camera centres after the fit, as a share of their spread
MAX_PART_RMS = 0.05
SAME_POINT = 10.0  # a shared tie point is one point within this many times the median distance after the fit


def _keys(xy: np.ndarray) -> np.ndarray:
    """A key per keypoint: its position rounded to half a pixel (the same photo gives the same keypoints)."""
    q = np.round(np.asarray(xy, np.float64) * 2.0).astype(np.int64)
    return q[:, 0] * 1_000_003 + q[:, 1]


def shared_tracks(main: Reconstruction, other: Reconstruction, ids) -> tuple[np.ndarray, np.ndarray]:
    """Point ids of ``other`` and of ``main`` that are the same keypoint of a photo both models hold."""
    a_ids, b_ids = [], []
    for i in ids:
        oa, ob = main.observations.get(i), other.observations.get(i)
        if oa is None or ob is None:
            continue
        ma, mb = oa.point_ids >= 0, ob.point_ids >= 0
        ka, kb = _keys(oa.xy[ma]), _keys(ob.xy[mb])
        common, ia, ib = np.intersect1d(ka, kb, return_indices=True)
        if len(common):
            a_ids.append(oa.point_ids[ma][ia])
            b_ids.append(ob.point_ids[mb][ib])
    if not a_ids:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    b, a = np.concatenate(b_ids), np.concatenate(a_ids)
    # one partner per point of the other model: the first one found
    b, first = np.unique(b, return_index=True)
    return b, a[first]


def fit_parts(main: Reconstruction, other: Reconstruction) -> dict | None:
    """Similarity from ``other`` to ``main`` by the photos both hold: their camera centres and the tie
    points seen in them, outliers left out. None when the two share too few photos or do not agree."""
    ids = sorted(set(main.poses) & set(other.poses))
    if len(ids) < MIN_SHARED_PHOTOS:
        return None
    ca, cb = main.centers(ids), other.centers(ids)
    pb, pa = shared_tracks(main, other, ids)
    ia, ib = main.point_index(pa), other.point_index(pb)
    ok = (ia >= 0) & (ib >= 0)
    pa, pb, ia, ib = pa[ok], pb[ok], ia[ok], ib[ok]
    src = np.concatenate([cb, other.points[ib]]) if len(ib) else cb
    dst = np.concatenate([ca, main.points[ia]]) if len(ia) else ca
    fit = _fit(src, dst)
    if fit is None:
        return None
    T = fit[0]
    keep = np.ones(len(src), bool)
    for _ in range(3):  # leave out tie points that the two parts placed differently
        r = np.linalg.norm(T.apply(src) - dst, axis=1)
        limit = max(3.0 * float(np.median(r[keep])), 1e-9)
        keep = r <= limit
        keep[: len(ids)] = True  # the camera centres always count
        if keep.sum() < MIN_SHARED:
            return None
        T = umeyama(src[keep], dst[keep])
    spread = float(np.sqrt(((ca - ca.mean(axis=0)) ** 2).sum(axis=1).mean()))
    rms = float(np.sqrt(((T.apply(cb) - ca) ** 2).sum(axis=1).mean()))
    rel = rms / spread if spread > 0 else np.inf
    if not np.isfinite(rel) or rel > MAX_PART_RMS:
        log.warning("the %d photos two parts share are placed differently in them (%.1f %% of their spread)",
                    len(ids), 100 * rel)
        return None
    # a tie point both parts found at the same keypoint of a shared photo is one point; only one placed far
    # off (a wrong match in one of the parts) stays apart
    r = np.linalg.norm(T.apply(src) - dst, axis=1)
    same = r[len(ids):] <= SAME_POINT * max(float(np.median(r[keep])), 1e-9)
    return {"T": T, "photos": len(ids), "points": int(same.sum()), "relative_rms": rel,
            "same": dict(zip(pb[same].tolist(), pa[same].tolist()))}


def merge_part(main: Reconstruction, other: Reconstruction, T: Similarity, same: dict[int, int]) -> Reconstruction:
    """``main`` with the photos and tie points of the part ``other`` (moved by ``T``).

    A tie point of ``other`` that is the same keypoint of a shared photo as a point of ``main``
    (``same``: its id -> the id in ``main``) becomes that point, so the photos of both parts observe
    one point; the other tie points are added, and their keypoints in the shared photos are linked."""
    moved = other.transform(T.s, T.R, T.t, main.frame)
    first = int(main.point_ids.max()) + 1 if len(main.point_ids) else 0
    add = ~np.isin(moved.point_ids, np.fromiter(same, np.int64, len(same)))
    new_old = moved.point_ids[add]
    new_ids = np.arange(first, first + len(new_old), dtype=np.int64)
    keys = np.concatenate([np.fromiter(same, np.int64, len(same)), new_old])
    vals = np.concatenate([np.fromiter(same.values(), np.int64, len(same)), new_ids])
    order = np.argsort(keys, kind="stable")
    keys, vals = keys[order], vals[order]

    def remap(pids: np.ndarray) -> np.ndarray:
        pids = np.asarray(pids, np.int64)
        out = np.full(len(pids), -1, np.int64)
        if not len(keys):
            return out
        pos = np.clip(np.searchsorted(keys, pids), 0, len(keys) - 1)
        hit = (pids >= 0) & (keys[pos] == pids)
        out[hit] = vals[pos[hit]]
        return out

    cameras = dict(main.cameras)
    images = dict(main.images)
    poses = dict(main.poses)
    obs = dict(main.observations)
    for i, im in moved.images.items():
        images.setdefault(i, im)
    for i in moved.poses:
        o = moved.observations.get(i)
        if i not in main.poses:
            cid = moved.images[i].camera_id
            cameras.setdefault(cid, moved.cameras[cid])
            images[i] = moved.images[i]
            poses[i] = moved.poses[i]
            if o is not None:
                obs[i] = Observations(o.xy, remap(o.point_ids))
            continue
        # a photo of both parts: its keypoints that only the other part triangulated join the new points
        if o is None or i not in obs:
            continue
        mine = obs[i]
        theirs = remap(o.point_ids)
        new = np.isin(theirs, new_ids)
        if not new.any():
            continue
        pids = mine.point_ids.copy()
        oxy, oid = o.xy[new], theirs[new]
        _, im, it = np.intersect1d(_keys(mine.xy), _keys(oxy), return_indices=True)
        free = pids[im] < 0  # a keypoint the main part did not triangulate takes the new point
        pids[im[free]] = oid[it[free]]
        extra = np.ones(len(oid), bool)
        extra[it] = False  # a keypoint the main part does not hold at all is added
        obs[i] = Observations(np.concatenate([mine.xy, oxy[extra]]), np.concatenate([pids, oid[extra]]))
    return Reconstruction(
        cameras, images, poses,
        np.concatenate([main.point_ids, new_ids]).astype(np.int64),
        np.concatenate([main.points, moved.points[add]]),
        np.concatenate([main.colors, moved.colors[add]]) if len(moved.colors) else main.colors,
        np.concatenate([main.errors, moved.errors[add]]) if len(moved.errors) else main.errors,
        obs, main.frame,
    )


def join_parts(parts: list[Reconstruction]) -> tuple[Reconstruction, list[dict], list[int]]:
    """Join the models of overlapping parts of one block into one model, starting from the largest and
    adding each time the part that shares the most photos with what is joined so far.

    Returns the joined model, one entry per part and the parts that could not be joined (by index)."""
    order = sorted(range(len(parts)), key=lambda k: -len(parts[k].poses))
    entries = {k: {"part": k + 1, "photos": len(parts[k].poses)} for k in order}
    start = order[0]
    joined = parts[start]
    entries[start]["joined"] = True
    todo = order[1:]
    while todo:
        best = max(todo, key=lambda k: len(set(joined.poses) & set(parts[k].poses)))
        tried = [best] + [k for k in todo if k != best]
        done = None
        for k in tried:
            fit = fit_parts(joined, parts[k])
            if fit is None:
                continue
            joined = merge_part(joined, parts[k], fit["T"], fit["same"])
            entries[k].update(joined=True, shared_photos=fit["photos"], shared_points=fit["points"],
                              relative_rms=round(fit["relative_rms"], 5))
            log.info("part %d (%d photos) joined by %d shared photos and %d tie points", k + 1,
                     len(parts[k].poses), fit["photos"], fit["points"])
            done = k
            break
        if done is None:
            break
        todo.remove(done)
    for k in todo:
        entries[k]["joined"] = False
        log.warning("part %d (%d photos) shares too few photos with the other parts to be joined; it is "
                    "placed by its camera positions or control points if it can be", k + 1, len(parts[k].poses))
    return joined, [entries[k] for k in sorted(entries)], todo

"""Georeferencing of an SfM reconstruction.

Phase 1 uses a robust 7-parameter similarity fitted to camera positions
(EXIF, RTK or a trajectory) and/or ground control points. The bundle
adjustment with GCP and camera position constraints replaces this in a
later phase; this module then provides its starting values.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from topolux.core.model import ControlSet, Frame, Reconstruction
from topolux.georef import crs as crsmod
from topolux.georef.accuracy import residual_stats
from topolux.georef.helmert import Similarity, ransac_similarity, umeyama
from topolux.georef.triangulate import triangulate_control

log = logging.getLogger(__name__)


@dataclass
class GeorefResult:
    recon: Reconstruction
    transform: Similarity
    method: str
    frame: Frame
    report: dict = field(default_factory=dict)


def _priors_in_target(recon: Reconstruction, target: str):
    ids, llh, sig = [], [], []
    for iid in recon.registered_ids:
        p = recon.images[iid].prior
        if p is not None:
            ids.append(iid)
            llh.append((p.lat, p.lon, p.h))
            sig.append(p.sigma)
    if not ids:
        return [], np.zeros((0, 3)), np.zeros((0, 3))
    xyz = crsmod.transform(np.array(llh), "EPSG:4979", target)
    return ids, xyz, np.array(sig, float)


def _first_prior(recon: Reconstruction):
    for im in recon.images.values():
        if im.prior is not None:
            return im.prior.lat, im.prior.lon, im.prior.h
    return None


MIN_EXTENT_SIGMA = 10.0  # positions are kept when the cameras spread over this many times their noise


def positions_usable(recon: Reconstruction, policy: str = "auto") -> tuple[bool, str]:
    """Whether the camera positions should georeference the model, and why not.

    With ``policy = "auto"`` positions are left out when their spread is small
    against their noise (phone GPS inside a room or around one object).
    """
    pri = [recon.images[i].prior for i in recon.registered_ids if recon.images[i].prior is not None]
    if policy == "use" or not pri:
        return True, ""
    if policy == "ignore":
        return False, "georef.positions = \"ignore\""
    sig_h = float(np.median([max(p.sigma[0], p.sigma[1]) for p in pri]))
    if len(pri) >= 3:
        llh = np.array([(p.lat, p.lon, p.h) for p in pri])
        enu = crsmod.transform(llh, "EPSG:4979", crsmod.local_enu_crs(*llh.mean(0)))
        extent = float(np.linalg.norm(enu[:, :2].max(0) - enu[:, :2].min(0)))
        if extent < MIN_EXTENT_SIGMA * sig_h:
            return False, (f"the camera positions spread over {extent:.1f} m with a noise of about {sig_h:.1f} m, "
                           "too little to orient the model")
    return True, ""


def strip_priors(recon: Reconstruction) -> Reconstruction:
    """Copy of ``recon`` without camera position priors."""
    from dataclasses import replace

    out = Reconstruction(cameras=recon.cameras, images={k: replace(v, prior=None) for k, v in recon.images.items()},
                         poses=recon.poses, observations=recon.observations, point_ids=recon.point_ids,
                         points=recon.points, colors=recon.colors, errors=recon.errors, frame=recon.frame)
    return out


CHECK_SPAN = 0.005  # control points may disagree by this share of their spread before one is flagged
CHECK_MIN_M = 0.1
CHECK_SUBSETS = 400


def check_control(names: list[str], model: np.ndarray, surveyed: np.ndarray, sigma: np.ndarray | None = None) -> dict:
    """Which control points agree with each other.

    ``model`` holds the points triangulated from their marks (any frame) and
    ``surveyed`` their coordinates. A 7-parameter fit spreads the error of one
    point marked on the wrong target, or under another point's name, over all
    points, so the residuals alone do not show which point is wrong. Every
    three points are fitted on their own; the largest set of points that one of
    these fits places within the tolerance is taken as consistent, and each
    point is then checked against a fit to the consistent points without it.

    Returns ``threshold_m``, per point ``errors`` (metres, against the others),
    ``suspects`` (points that do not fit the others) and ``agree`` (``False``
    when no clear majority of the points agrees, so no single point can be named).
    """
    import itertools

    model = np.asarray(model, float).reshape(-1, 3)
    surveyed = np.asarray(surveyed, float).reshape(-1, 3)
    n = len(names)
    out: dict = {"n": n}
    if n < 4:
        return out
    span = float(np.max(np.linalg.norm(surveyed[:, None, :] - surveyed[None, :, :], axis=2)))
    sig = float(np.median(np.linalg.norm(np.asarray(sigma, float).reshape(-1, 3), axis=1))) if sigma is not None \
        else 0.0
    thr = max(CHECK_MIN_M, CHECK_SPAN * span, 5.0 * sig)
    out["threshold_m"] = thr
    combos = list(itertools.combinations(range(n), 3))
    if len(combos) > CHECK_SUBSETS:
        rng = np.random.default_rng(0)
        combos = [combos[i] for i in rng.choice(len(combos), CHECK_SUBSETS, replace=False)]
    best_sets: set[tuple] = set()
    best_count, best_sum = 0, np.inf
    for c in combos:
        c = list(c)
        span_c = np.linalg.svd(model[c] - model[c].mean(0), compute_uv=False)
        if span_c[1] <= 1e-3 * max(span_c[0], 1e-12):
            continue  # three points in a line fix no rotation about it
        try:
            sim = umeyama(model[c], surveyed[c])
        except (ValueError, np.linalg.LinAlgError):
            continue
        if not np.isfinite(sim.s) or sim.s <= 0:
            continue
        d = np.linalg.norm(sim.apply(model) - surveyed, axis=1)
        inl = d < thr
        k = int(inl.sum())
        if k < 3:
            continue
        tot = float(d[inl].sum())
        key = tuple(np.flatnonzero(inl))
        if k > best_count or (k == best_count and tot < best_sum - 1e-9):
            if k > best_count:
                best_sets = set()
            best_count, best_sum = k, tot
        if k == best_count:
            best_sets.add(key)
    if not best_sets:
        out["agree"] = False
        out["suspects"] = []
        return out
    keep = np.zeros(n, bool)
    keep[list(min(best_sets, key=lambda t: t))] = True
    # refit on the consistent points, each point checked against the others
    for _ in range(3):
        idx = np.flatnonzero(keep)
        sim = umeyama(model[idx], surveyed[idx])
        d = np.linalg.norm(sim.apply(model) - surveyed, axis=1)
        new = d < thr
        if new.sum() < 3 or np.array_equal(new, keep):
            break
        keep = new
    errors = np.empty(n)
    idx = np.flatnonzero(keep)
    for i in range(n):
        others = idx[idx != i]
        if len(others) < 3:
            others = idx
        sim = umeyama(model[others], surveyed[others])
        errors[i] = float(np.linalg.norm(sim.apply(model[i:i + 1])[0] - surveyed[i]))
    # a clear majority, found by one set of points only
    clear = len(best_sets) == 1 and keep.sum() >= max(3, n // 2 + 1) and (keep.sum() > 3 or n == 4)
    out["errors"] = {nm: float(e) for nm, e in zip(names, errors)}
    out["agree"] = bool(clear or keep.all())
    out["suspects"] = [nm for nm, e, k in zip(names, errors, keep) if not k and e > thr] if clear else []
    return out


def georeference(recon: Reconstruction, control: ControlSet | None, target: str | None,
                 method: str = "auto", ransac_threshold_m: float = 3.0, ransac_iterations: int = 500,
                 positions: str = "auto") -> GeorefResult:
    control = control.surveyed() if control is not None else None  # tie points carry no coordinates
    control = control if control is not None and control.points else None
    ignored = ""
    if method in ("auto", "positions", "both"):
        policy = positions if method == "auto" else ("ignore" if positions == "ignore" else "use")
        ok, ignored = positions_usable(recon, policy)
        if not ok:
            if method != "auto":
                raise ValueError(f"georef.method = {method!r} needs camera positions, but {ignored}")
            recon = strip_priors(recon)
            log.info("camera positions left out: %s", ignored)
    res = _georeference(recon, control, target, method, ransac_threshold_m, ransac_iterations)
    if ignored:
        res.report["positions_ignored"] = ignored
    return res


def _georeference(recon: Reconstruction, control: ControlSet | None, target: str | None,
                  method: str = "auto", ransac_threshold_m: float = 3.0, ransac_iterations: int = 500
                  ) -> GeorefResult:

    # target CRS
    ref = _first_prior(recon)
    if target is None and ref is None and control is not None and control.crs:
        target = control.crs
    if target is None and ref is None:
        if method not in ("auto", "none"):
            raise ValueError("georeferencing needs camera positions, control points or a target CRS")
        return GeorefResult(recon, Similarity.identity(), "none", recon.frame, {"method": "none"})
    target = crsmod.choose_target_crs(target, *(ref or (0.0, 0.0, 0.0)))
    if crsmod.is_geographic(target):
        raise ValueError(f"target CRS {target} is geographic; use a projected CRS (meters)")

    ids, prior_xyz, prior_sig = _priors_in_target(recon, target)

    tri, gcp_names, cp_names = {}, [], []
    ctrl_xyz = {}
    if control is not None:
        names = list(control.points)
        xyz = np.array([control.points[n].xyz for n in names])
        src_crs = control.crs or target
        xyz_t = crsmod.transform(xyz, src_crs, target) if src_crs != target else xyz
        ctrl_xyz = dict(zip(names, xyz_t))
        tri = triangulate_control(recon, control)
        gcp_names = [n for n in tri if control.points[n].role == "gcp"]
        cp_names = [n for n in tri if control.points[n].role == "cp"]

    if method == "auto" and control is not None and len(gcp_names) < 3:
        log.info("%d control points with the control role are marked in two or more aligned photos; three are needed "
                 "to place the model with them", len(gcp_names))
    if method == "auto":
        if len(gcp_names) >= 3:
            method = "both" if len(ids) >= 3 else "gcp"
        elif len(ids) >= 3:
            method = "positions"
        else:
            method = "none"

    pts_for_offset = prior_xyz if len(prior_xyz) else np.array(list(ctrl_xyz.values()) or [[0, 0, 0]])
    offset = np.floor(np.median(pts_for_offset, axis=0))
    frame = Frame(target, tuple(float(v) for v in offset))

    centers = recon.centers(ids) if ids else np.zeros((0, 3))
    dst_cam = prior_xyz - offset
    w_cam = 1.0 / np.maximum(np.mean(prior_sig**2, axis=1), 1e-6) if len(ids) else np.zeros(0)
    pos_inliers = np.ones(len(ids), bool)
    rep: dict = {"target_crs": target, "offset": offset.tolist()}

    if method == "none":
        return GeorefResult(recon, Similarity.identity(), "none", recon.frame, {"method": "none"})
    if method in ("positions", "both"):
        if len(ids) < 3:
            raise ValueError("at least 3 registered images with positions are needed")
        sim, pos_inliers = ransac_similarity(centers, dst_cam, ransac_threshold_m, ransac_iterations, w_cam)
        rep["position_inliers"] = int(pos_inliers.sum())
        rep["position_outliers"] = [recon.images[i].name for i, ok in zip(ids, pos_inliers) if not ok]
    if method in ("gcp", "both"):
        if len(gcp_names) < 3:
            raise ValueError("at least 3 GCPs measured in two or more images are needed")
        src_g = np.array([tri[n][0] for n in gcp_names])
        dst_g = np.array([ctrl_xyz[n] for n in gcp_names]) - offset
        w_g = np.array([1.0 / max(np.mean(np.square(control.points[n].sigma)), 1e-8) for n in gcp_names])
        if method == "both":
            src = np.vstack([centers[pos_inliers], src_g])
            dst = np.vstack([dst_cam[pos_inliers], dst_g])
            w = np.concatenate([w_cam[pos_inliers], w_g])
            sim = umeyama(src, dst, w)
        else:
            sim = umeyama(src_g, dst_g, w_g)

    out = recon.transform(sim.s, sim.R, sim.t, frame)
    rep["method"] = method
    rep["scale"] = sim.s

    if len(ids):
        res = sim.apply(centers) - dst_cam
        rep["camera_positions"] = residual_stats(res[pos_inliers])
        rep["camera_residuals"] = [
            {"image": recon.images[i].name, "dx": float(r[0]), "dy": float(r[1]), "dz": float(r[2]),
             "inlier": bool(ok)} for i, r, ok in zip(ids, res, pos_inliers)
        ]
    for role, names in (("gcp", gcp_names), ("cp", cp_names)):
        rows = []
        for n in names:
            X = sim.apply(tri[n][0].reshape(1, 3))[0] + offset
            d = X - ctrl_xyz[n]
            rows.append({"name": n, "dx": float(d[0]), "dy": float(d[1]), "dz": float(d[2]),
                         "views": int(tri[n][2]), "reproj_px": float(np.mean(tri[n][1])),
                         "x": float(ctrl_xyz[n][0]), "y": float(ctrl_xyz[n][1]), "z": float(ctrl_xyz[n][2])})
        rep[f"{role}_residuals"] = rows
        rep[f"{role}_stats"] = residual_stats(np.array([[r["dx"], r["dy"], r["dz"]] for r in rows]))
    if control is not None:
        rep["control_not_triangulated"] = sorted(set(control.points) - set(tri))
        ground = control_ground(out, {n: ctrl_xyz[n] - offset for n in ctrl_xyz})
        if ground:
            rep["control_ground"] = ground
        if len(gcp_names) >= 4:
            rep["gcp_check"] = check_control(gcp_names, np.array([tri[n][0] for n in gcp_names]),
                                             np.array([ctrl_xyz[n] for n in gcp_names]),
                                             np.array([control.points[n].sigma for n in gcp_names]))
            log_control_check(rep["gcp_check"])
    log_fit(rep)
    return GeorefResult(out, sim, method, frame, rep)


def control_ground(recon: Reconstruction, points: dict[str, np.ndarray]) -> dict[str, float]:
    """Height of the model's ground minus the surveyed height at each control point (model frame), in metres.

    Targets lie on the ground, so before any mark this shows a vertical offset of
    the model (one value for all points) or a tilt or bend (values that change
    across the block).
    """
    from topolux.georef.marking import ground_height

    P = np.asarray(recon.points, float)
    if len(P) < 50:
        return {}
    if len(P) > 400_000:
        P = P[:: len(P) // 400_000 + 1]
    out = {}
    for name, X in points.items():
        X = np.asarray(X, float)
        if not np.all(np.isfinite(X)):
            continue
        g = ground_height(P, X)
        if g is not None:
            out[name] = float(g - X[2])
    return out


def log_fit(rep: dict):
    """Log how well a georeferencing fits: camera positions, scale and every control point."""
    cp = rep.get("camera_positions") or {}
    if cp.get("n"):
        total = len(rep.get("camera_residuals") or []) or cp["n"]
        log.info("camera positions: %d of %d used, RMS XY %.2f m, Z %.2f m, largest XY %.2f m, Z %.2f m; "
                 "scale %.6f", cp["n"], total, cp["rmse_xy"], cp["rmse_z"], cp["max_abs_xy"], cp["max_abs_z"],
                 rep.get("scale", float("nan")))
    for role, title in (("gcp", "control point"), ("cp", "check point")):
        for r in rep.get(f"{role}_residuals") or []:
            log.info("%s %s: XY %.2f m, Z %+.2f m (%d photos, %.1f px)", title, r["name"], np.hypot(r["dx"], r["dy"]),
                     r["dz"], r["views"], r.get("reproj_px") or 0.0)
    g = rep.get("control_ground")
    if g:
        v = np.array(list(g.values()))
        log.info("model ground minus surveyed height at %d control points: median %+.2f m, from %+.2f to %+.2f m",
                 len(v), float(np.median(v)), float(v.min()), float(v.max()))


def log_control_check(chk: dict):
    if chk.get("suspects"):
        log.warning("control points that do not fit the others (check their marks): %s", ", ".join(
            f"{n} {chk['errors'][n]:.2f} m" for n in chk["suspects"]))
    elif chk.get("agree") is False:
        log.warning("the marked control points do not agree with each other within %.2f m; check that each is "
                    "marked on its own target", chk.get("threshold_m", 0.0))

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


def georeference(recon: Reconstruction, control: ControlSet | None, target: str | None,
                 method: str = "auto", ransac_threshold_m: float = 3.0, ransac_iterations: int = 500
                 ) -> GeorefResult:
    control = control if control is not None and control.points else None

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
    return GeorefResult(out, sim, method, frame, rep)

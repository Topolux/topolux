"""Precision of the adjusted parameters from the inverse normal matrix.

The reduced camera system of the last Gauss-Newton step (points
eliminated, no damping) is inverted for the columns that are needed:
all intrinsics and the poses (all of them for small blocks, an even sample
for large ones). Scaled by the a posteriori variance factor
``sigma0^2 = 2 cost / redundancy`` this is the covariance of the intrinsics
and of the camera poses.

Without camera positions or ground control the datum is the first camera
(its pose and one coordinate of the second are fixed), so position
uncertainties would only describe the distance from that camera; they are
reported for georeferenced blocks only.
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace

import numpy as np

from topolux.ba.problem import INTR_DIM, INTRINSIC_NAMES, POSE_DIM, BundleOptions, BundleProblem

log = logging.getLogger(__name__)

CORRELATION_WARN = 0.9
MAX_POSES_DENSE = 400   # all poses up to this many when the system is solved densely
POSE_SAMPLE = 24        # poses evaluated in large blocks (each costs six iterative solves)
MIN_POSE_OBS = 6        # poses seen in fewer points are held fixed (their own precision is not reported)


def covariance_columns(problem: BundleProblem, cols, options: BundleOptions | None = None,
                       native: bool | None = None) -> dict:
    """Columns ``cols`` of the inverse reduced system; same result from the compiled and the NumPy code."""
    from topolux import accel

    o = options or BundleOptions()
    cols = np.ascontiguousarray(cols, dtype=np.int64)
    use_native = accel.using_native() if native is None else (native and accel.native_available())
    p = problem
    if use_native:
        from topolux import _core  # type: ignore[attr-defined]

        d = dict(_core.bundle_covariance(
            p.R, p.t, p.intr, p.pose_cam, p.pose_free, p.intr_free, p.X, p.point_free, p.obs_pose, p.obs_point,
            p.obs_uv, p.obs_sigma, p.center_prior, p.center_sigma, p.lever_arm, p.point_prior, p.point_sigma,
            p.obs_time, p.motion, p.motion_free, p.motion_prior, p.motion_sigma, cols, huber=o.huber,
            dense_max_dim=o.dense_max_dim, pcg_max_iterations=max(1000, o.pcg_max_iterations), pcg_tolerance=1e-10,
            rig=p.rig_args()))
        d["backend"] = "native"
    else:
        from topolux.ba import _numpy

        d = _numpy.covariance_columns(p, o, cols)
        d["backend"] = "numpy"
    d["columns"] = np.asarray(d["columns"])
    d["free"] = np.asarray(d["free"]).astype(bool)
    return d


def _redundancy(p: BundleProblem, free: np.ndarray, valid_obs: int) -> int:
    n_obs = 2 * valid_obs
    n_obs += int(np.sum(np.isfinite(p.center_sigma) & (p.center_sigma > 0)))
    pf = p.point_free.astype(bool)
    n_obs += int(np.sum((np.isfinite(p.point_sigma) & (p.point_sigma > 0))[pf]))
    if p.sensor_dim:
        n_obs += int(np.sum(np.isfinite(p.sensor_sigma) & (p.sensor_sigma > 0) & p.sensor_free.astype(bool)))
    n_par = int(free.sum()) + 3 * int(np.count_nonzero(np.bincount(p.obs_point[pf[p.obs_point]],
                                                                    minlength=len(p.X))))
    return n_obs - n_par


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def center_jacobian(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """d C / d (w, dt) of the camera centre C = -R^T t for R' = Rod(w) R, t' = t + dt (3 x 6)."""
    return np.hstack([-R.T @ _skew(t), -R.T])


def absolute(p: BundleProblem) -> bool:
    """True when positions or control points fix the datum."""
    def used(prior, sigma):
        return bool(np.any(np.isfinite(prior) & np.isfinite(sigma) & (sigma > 0)))

    return used(p.center_prior, p.center_sigma) or used(p.point_prior, p.point_sigma)


def estimate(p: BundleProblem, options: BundleOptions | None = None, native: bool | None = None,
             pose_sample: int | None = None) -> dict:
    """Intrinsic and pose precision of an adjusted problem.

    Returns ``sigma0``, per camera ``intrinsics`` (sigma by name and pairs
    with a correlation above 0.9), and per evaluated pose the standard
    deviations of the camera centre (m) and of the rotation (degrees).
    """
    t0 = time.perf_counter()
    o = options or BundleOptions()
    N, C, _, _ = p.sizes
    seen = np.bincount(p.obs_pose, minlength=N)
    weak = (seen < MIN_POSE_OBS) & p.pose_free.any(axis=1)
    motion = bool(p.motion_free.any())
    if weak.any() or motion:
        p = p.copy()
        p.pose_free[weak] = 0  # a pose without enough points makes the system singular
        p.motion_free[:] = 0  # rolling shutter motion counts as known here
    NS = p.n_sensor_blocks
    n_red = POSE_DIM * N + INTR_DIM * C + 6 * NS
    dense = n_red <= o.dense_max_dim
    want = pose_sample if pose_sample is not None else (N if dense and N <= MAX_POSES_DENSE else POSE_SAMPLE)
    poses = np.unique(np.linspace(0, N - 1, min(N, want)).round().astype(int)) if want > 0 and N else np.zeros(0, int)
    if not absolute(p):
        poses = poses[:0]
    intr_cols = POSE_DIM * N + np.arange(INTR_DIM * C)
    pose_cols = (POSE_DIM * poses[:, None] + np.arange(POSE_DIM)).ravel()
    sensor_cols = POSE_DIM * N + INTR_DIM * C + np.arange(6 * NS)
    cols = np.concatenate([intr_cols[p.intr_free.ravel().astype(bool)], pose_cols,
                           sensor_cols[p.sensor_free.ravel().astype(bool)] if NS else sensor_cols]).astype(np.int64)
    out: dict = {"datum": "positions or control points" if absolute(p) else "first camera",
                 "poses_evaluated": int(len(poses)), "poses": int(N)}
    if len(cols) == 0:
        return out
    try:
        try:
            d = covariance_columns(p, cols, o, native)
            dense_failed = d["solver"].startswith("dense") and not d.get("ok", True)
        except np.linalg.LinAlgError:
            dense_failed = True
        if dense_failed:  # nearly singular for the direct solver; the iterative one still gives the columns
            d = covariance_columns(p, cols, replace(o, dense_max_dim=0), native)
    except (np.linalg.LinAlgError, ValueError, RuntimeError) as e:
        log.warning("parameter precision not available: %s", e)
        out["error"] = str(e)
        return out
    if weak.any():
        out["weak_poses"] = int(weak.sum())
    if motion:
        out["motion_held"] = True
    free = d["free"]
    red = _redundancy(p, free, int(d["valid_obs"]))
    s0sq = 2.0 * float(d["cost"]) / red if red > 0 else 1.0
    out.update(sigma0=float(np.sqrt(s0sq)), redundancy=int(red), solver=d["solver"], backend=d["backend"],
               linear_iterations=int(d["linear_iterations"]))
    if not d.get("ok", True):
        out["warning"] = "the linear solver did not converge for every column"
    pos = {int(c): k for k, c in enumerate(cols)}
    cov_cols = d["columns"] * s0sq  # (k, n_red)

    def block(idx: np.ndarray) -> np.ndarray:
        m = np.full((len(idx), len(idx)), np.nan)
        for a, ia in enumerate(idx):
            if ia in pos and free[ia]:
                row = cov_cols[pos[ia]]
                for b, ib in enumerate(idx):
                    if free[ib]:
                        m[a, b] = row[ib]
        return m

    cams = []
    for c in range(C):
        idx = POSE_DIM * N + INTR_DIM * c + np.arange(INTR_DIM)
        S = block(idx)
        sig = np.sqrt(np.where(np.diag(S) > 0, np.diag(S), np.nan))
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = S / np.outer(sig, sig)
        pairs = []
        for a in range(INTR_DIM):
            for b in range(a + 1, INTR_DIM):
                r = corr[a, b]
                if np.isfinite(r) and abs(r) > CORRELATION_WARN:
                    pairs.append([INTRINSIC_NAMES[a], INTRINSIC_NAMES[b], round(float(r), 3)])
        cams.append({"sigma": {n: (float(v) if np.isfinite(v) else None) for n, v in zip(INTRINSIC_NAMES, sig)},
                     "correlation": [[(round(float(v), 4) if np.isfinite(v) else None) for v in row] for row in corr],
                     "high_correlation": pairs})
    out["intrinsics"] = cams
    if NS:  # rig sensors: rotation (deg) and offset (m) relative to the reference camera
        sens = []
        for s_ in range(NS):
            d6 = np.diag(block(POSE_DIM * N + INTR_DIM * C + 6 * s_ + np.arange(6)))
            sd6 = np.sqrt(np.where(d6 > 0, d6, np.nan))
            sens.append({"rotation_deg": [float(np.degrees(v)) if np.isfinite(v) else None for v in sd6[:3]],
                         "offset_m": [float(v) if np.isfinite(v) else None for v in sd6[3:]]})
        out["sensors"] = sens
    rows = []
    for i in poses:
        idx = POSE_DIM * i + np.arange(POSE_DIM)
        S6 = block(idx)
        if not np.all(np.isfinite(np.diag(S6))):
            S6 = np.where(np.isfinite(S6), S6, 0.0)
        J = center_jacobian(p.R[i], p.t[i])
        Sc = J @ S6 @ J.T
        sc = np.sqrt(np.clip(np.diag(Sc), 0, None))
        sw = np.degrees(np.sqrt(np.clip(np.diag(S6)[:3], 0, None)))
        rows.append((int(i), *map(float, sc), *map(float, sw)))
    out["pose_rows"] = rows  # pose index, sx, sy, sz (m), sigma of the rotation about x, y, z (deg)
    out["seconds"] = round(time.perf_counter() - t0, 3)
    return out


def position_stats(rows) -> dict:
    """Mean and largest standard deviations of the evaluated camera centres and rotations."""
    if not rows:
        return {}
    a = np.array([r[1:] for r in rows], float)
    keys = ("x", "y", "z", "omega", "phi", "kappa")
    return {"mean": dict(zip(keys, map(float, a.mean(axis=0)))), "max": dict(zip(keys, map(float, a.max(axis=0)))),
            "n": len(rows)}

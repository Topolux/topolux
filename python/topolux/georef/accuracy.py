"""Accuracy statistics: residuals, RMSE and reprojection errors."""

from __future__ import annotations

import numpy as np

from topolux.core.camera import project


def residual_stats(res: np.ndarray) -> dict:
    """RMSE and mean of (N, 3) residuals (x, y, z)."""
    res = np.asarray(res, float).reshape(-1, 3)
    if len(res) == 0:
        return {"n": 0}
    rms = np.sqrt(np.mean(res**2, axis=0))
    return {
        "n": int(len(res)),
        "rmse_x": float(rms[0]),
        "rmse_y": float(rms[1]),
        "rmse_z": float(rms[2]),
        "rmse_xy": float(np.sqrt(rms[0] ** 2 + rms[1] ** 2)),
        "rmse_xyz": float(np.sqrt(np.sum(rms**2))),
        "mean_x": float(res[:, 0].mean()),
        "mean_y": float(res[:, 1].mean()),
        "mean_z": float(res[:, 2].mean()),
        "max_abs_xy": float(np.max(np.hypot(res[:, 0], res[:, 1]))),
        "max_abs_z": float(np.max(np.abs(res[:, 2]))),
    }


def reprojection_errors(recon) -> np.ndarray:
    """Reprojection error (px) of every triangulated observation."""
    out = []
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
        brown = recon.cameras[recon.images[iid].camera_id].brown
        uv, _ = project(recon.points[idx[ok]], pose.R, pose.t, brown)
        out.append(np.linalg.norm(uv - obs.xy[m][ok], axis=1))
    return np.concatenate(out) if out else np.zeros(0)


def summary(values: np.ndarray) -> dict:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"n": 0}
    return {
        "n": int(len(v)),
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "rms": float(np.sqrt(np.mean(v**2))),
        "p95": float(np.percentile(v, 95)),
        "max": float(v.max()),
    }

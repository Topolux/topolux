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


ACCURACY_COLUMNS = ("role", "name", "x", "y", "z", "dx", "dy", "dz", "dxy", "dxyz", "views", "reproj_px")


def point_rows(acc: dict) -> list[dict]:
    """Control (``gcp``) and check (``cp``) point residuals of an accuracy report, one row per point.

    ``dxy`` is the horizontal and ``dxyz`` the 3D distance between the model
    and the surveyed coordinates (model minus survey, in metres).
    """
    out = []
    for role in ("gcp", "cp"):
        for r in acc.get(f"{role}_residuals") or []:
            dx, dy, dz = (float(r.get(k) or 0.0) for k in ("dx", "dy", "dz"))
            out.append({"role": role, "name": r.get("name", ""), "x": r.get("x"), "y": r.get("y"), "z": r.get("z"),
                        "dx": dx, "dy": dy, "dz": dz, "dxy": float(np.hypot(dx, dy)),
                        "dxyz": float(np.sqrt(dx * dx + dy * dy + dz * dz)), "views": r.get("views"),
                        "reproj_px": r.get("reproj_px")})
    return out


def write_accuracy_csv(path, acc: dict) -> int:
    """Write :func:`point_rows` of ``acc`` as CSV, followed by the RMSE of each role; returns the row count.

    The RMSE lines carry ``RMSE`` in the name column, the RMSE of X, Y, Z,
    XY and XYZ in the residual columns and the number of points in ``views``.
    """
    import csv
    from pathlib import Path

    rows = point_rows(acc)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def f(v, digits=4):
        return "" if v is None else f"{float(v):.{digits}f}"

    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(ACCURACY_COLUMNS)
        for r in rows:
            w.writerow([r["role"], r["name"], f(r["x"]), f(r["y"]), f(r["z"]), f(r["dx"]), f(r["dy"]), f(r["dz"]),
                        f(r["dxy"]), f(r["dxyz"]), r["views"] if r["views"] is not None else "",
                        f(r["reproj_px"], 3)])
        for role in ("gcp", "cp"):
            s = acc.get(f"{role}_stats") or {}
            if s.get("n"):
                w.writerow([role, "RMSE", "", "", "", f(s["rmse_x"]), f(s["rmse_y"]), f(s["rmse_z"]),
                            f(s["rmse_xy"]), f(s["rmse_xyz"]), s["n"], ""])
    return len(rows)

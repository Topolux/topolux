"""Multi-view triangulation of image measurements (control points)."""

from __future__ import annotations

import numpy as np

from topolux.core.camera import pixel_to_normalized, project
from topolux.core.rolling_shutter import pose_view


def triangulate(views, uvs) -> tuple[np.ndarray, np.ndarray]:
    """Linear (DLT) triangulation of one point seen in several images.

    ``views`` is a list of (brown, R, t); ``uvs`` the matching pixel
    coordinates. Returns the 3D point and per-view reprojection errors (px).
    """
    if len(views) < 2:
        raise ValueError("a point needs at least two image measurements")
    # condition the system: coordinates relative to the mean camera centre, in units of its spread
    centres = np.array([-np.linalg.solve(R, t) for _, R, t in views])
    c0 = centres.mean(axis=0)
    scale = max(float(np.sqrt(((centres - c0) ** 2).sum(axis=1).mean())), 1e-6)
    rows = []
    for (brown, R, t), uv in zip(views, uvs):
        xn = pixel_to_normalized(np.asarray(uv, float).reshape(1, 2), brown)[0]
        P = np.hstack([R * scale, (R @ c0 + t).reshape(3, 1)])
        rows.append(xn[0] * P[2] - P[0])
        rows.append(xn[1] * P[2] - P[1])
    A = np.array(rows)
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    _, _, Vt = np.linalg.svd(A)
    Xh = Vt[-1]
    X = c0 + scale * Xh[:3] / Xh[3]
    X = _refine(X, views, uvs)
    errs = np.linalg.norm(_residuals(X, views, uvs).reshape(-1, 2), axis=1)
    return X, errs


def _residuals(X, views, uvs) -> np.ndarray:
    return np.concatenate([project(X.reshape(1, 3), R, t, b)[0][0] - np.asarray(uv, float)
                           for (b, R, t), uv in zip(views, uvs)])


def _refine(X, views, uvs, iterations: int = 5) -> np.ndarray:
    """Gauss-Newton on the reprojection error from the linear solution (the DLT minimises an algebraic error)."""
    r = _residuals(X, views, uvs)
    if not np.all(np.isfinite(r)):
        return X
    cost = float(r @ r)
    for _ in range(iterations):
        h = 1e-6 * max(1.0, float(np.abs(X).max()))
        J = np.stack([(_residuals(X + h * e, views, uvs) - r) / h for e in np.eye(3)], axis=1)
        try:
            dx = np.linalg.lstsq(J, -r, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        Xn = X + dx
        rn = _residuals(Xn, views, uvs)
        cn = float(rn @ rn)
        if not np.isfinite(cn) or cn >= cost:
            break
        X, r, cost = Xn, rn, cn
        if np.abs(dx).max() < 1e-9 * max(1.0, float(np.abs(X).max())):
            break
    return X


def triangulate_control(recon, control):
    """Triangulate every control point measured in at least two registered images.

    Returns {name: (X in the reconstruction frame, errors px, n_views)}.
    """
    by_name = {im.name: i for i, im in recon.images.items() if i in recon.poses}
    out = {}
    for name in control.points:
        views, uvs = [], []
        for o in control.observations_of(name):
            iid = by_name.get(o.image)
            if iid is None:
                continue
            im = recon.images[iid]
            p = recon.poses[iid]
            cam = recon.cameras[im.camera_id]
            views.append((cam.brown, *pose_view(p, cam, o.uv)))
            uvs.append(o.uv)
        if len(views) >= 2:
            X, errs = triangulate(views, uvs)
            out[name] = (X, errs, len(views))
    return out

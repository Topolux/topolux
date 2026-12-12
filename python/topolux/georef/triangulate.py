"""Multi-view triangulation of image measurements (control points)."""

from __future__ import annotations

import numpy as np

from topolux.core.camera import pixel_to_normalized, project


def triangulate(views, uvs) -> tuple[np.ndarray, np.ndarray]:
    """Linear (DLT) triangulation of one point seen in several images.

    ``views`` is a list of (brown, R, t); ``uvs`` the matching pixel
    coordinates. Returns the 3D point and per-view reprojection errors (px).
    """
    if len(views) < 2:
        raise ValueError("a point needs at least two image measurements")
    rows = []
    for (brown, R, t), uv in zip(views, uvs):
        xn = pixel_to_normalized(np.asarray(uv, float).reshape(1, 2), brown)[0]
        P = np.hstack([R, t.reshape(3, 1)])
        rows.append(xn[0] * P[2] - P[0])
        rows.append(xn[1] * P[2] - P[1])
    A = np.array(rows)
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    _, _, Vt = np.linalg.svd(A)
    Xh = Vt[-1]
    X = Xh[:3] / Xh[3]
    errs = np.array(
        [np.linalg.norm(project(X.reshape(1, 3), R, t, b)[0][0] - np.asarray(uv)) for (b, R, t), uv in zip(views, uvs)]
    )
    return X, errs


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
            views.append((recon.cameras[im.camera_id].brown, p.R, p.t))
            uvs.append(o.uv)
        if len(views) >= 2:
            X, errs = triangulate(views, uvs)
            out[name] = (X, errs, len(views))
    return out

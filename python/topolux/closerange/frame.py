"""Local frame of a close range model: scale from known distances, axes, levelling.

Used when the model is not georeferenced (no usable GPS, no control in a
CRS). In order of preference:

1. three or more control points with local coordinates (no CRS), e.g. from
   a total station: similarity onto them;
2. otherwise the scale from scale bars and known distances (weighted least
   squares, outlying bars dropped), then the axes from three named points
   (origin, a point on +X, a point in the XY plane), or the up direction of
   the photos (cameras are held upright) as +Z.

Distances marked ``check`` and the ones dropped as outliers are reported
but not used.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from topolux.core.model import ControlObservation, Frame, Reconstruction
from topolux.core.rolling_shutter import pose_view
from topolux.georef.helmert import Similarity, umeyama
from topolux.georef.triangulate import triangulate

log = logging.getLogger(__name__)


def triangulate_points(recon: Reconstruction, obs: list[ControlObservation]) -> dict[str, tuple]:
    """{name: (X, reprojection errors px, views)} of every point measured in two or more registered images."""
    by_name = {im.name: i for i, im in recon.images.items() if i in recon.poses}
    groups: dict[str, list] = {}
    for o in obs:
        iid = by_name.get(o.image)
        if iid is not None:
            groups.setdefault(o.point, []).append((iid, o.uv))
    out = {}
    for name, items in groups.items():
        seen: dict[int, tuple] = {}
        for iid, uv in items:  # one measurement per image (manual file wins over detection order)
            seen.setdefault(iid, uv)
        if len(seen) < 2:
            continue
        cams = [recon.cameras[recon.images[i].camera_id] for i in seen]
        views = [(c.brown, *pose_view(recon.poses[i], c, uv)) for c, (i, uv) in zip(cams, seen.items())]
        try:
            X, errs = triangulate(views, list(seen.values()))
        except np.linalg.LinAlgError:
            continue
        if np.all(np.isfinite(X)):
            out[name] = (X, errs, len(views))
    return out


def scale_from_distances(points: dict[str, np.ndarray], distances: list[dict]) -> tuple[float | None, list[dict]]:
    """Scale factor from known distances and a row per distance.

    Each row has ``measured`` (model units), ``known``, ``used`` and, after
    :func:`distance_rows`, the error. Bars whose own scale is far from the
    median (more than 5 robust sigma and 1 %) are dropped.
    """
    rows = []
    for d in distances:
        a, b = d["a"], d["b"]
        row = {"a": a, "b": b, "known": float(d["length"]), "sigma": float(d.get("sigma", 0.001)),
               "check": bool(d.get("check", False)), "auto": bool(d.get("auto", False)), "measured": None,
               "used": False}
        if a in points and b in points:
            row["measured"] = float(np.linalg.norm(points[a] - points[b]))
        rows.append(row)
    cand = [r for r in rows if not r["check"] and r["measured"] and r["measured"] > 0]
    if not cand:
        return None, rows
    si = np.array([r["known"] / r["measured"] for r in cand])
    med = float(np.median(si))
    mad = 1.4826 * float(np.median(np.abs(si - med)))
    ok = np.abs(si - med) <= max(5.0 * mad, 0.01 * med)
    m = np.array([r["measured"] for r in cand])[ok]
    k = np.array([r["known"] for r in cand])[ok]
    w = 1.0 / np.square(np.array([r["sigma"] for r in cand])[ok])
    s = float(np.sum(w * k * m) / np.sum(w * m * m))
    for r, good in zip(cand, ok):
        r["used"] = bool(good)
        if not good:
            r["dropped"] = "outlier"
    return s, rows


def distance_rows(points: dict[str, np.ndarray], distances: list[dict]) -> list[dict]:
    """Rows of known against measured distances in the current (scaled) frame."""
    _, rows = scale_from_distances(points, distances)
    for r in rows:
        if r["measured"] is not None:
            r["error"] = r["measured"] - r["known"]
    return rows


def distance_stats(rows: list[dict], check: bool) -> dict:
    e = np.array([r["error"] for r in rows if "error" in r and r["check"] == check])
    if not len(e):
        return {}
    return {"count": int(len(e)), "rms": float(np.sqrt(np.mean(e**2))), "max_abs": float(np.abs(e).max()),
            "mean": float(e.mean())}


def _rotation_to_z(u: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector ``u`` to +Z."""
    u = u / np.linalg.norm(u)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(u, z)
    c = float(u @ z)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def camera_up(recon: Reconstruction) -> np.ndarray:
    """Mean up direction of the photos in the model frame (image rows run down)."""
    ups = np.array([-recon.poses[i].R[1] for i in recon.registered_ids])
    u = ups.mean(0)
    return u / max(np.linalg.norm(u), 1e-12)


def axes_rotation(origin: np.ndarray, xpt: np.ndarray, plane: np.ndarray) -> np.ndarray:
    """Rows are the local X, Y, Z axes expressed in the model frame."""
    x = xpt - origin
    x /= np.linalg.norm(x)
    p = plane - origin
    z = np.cross(x, p)
    if np.linalg.norm(z) < 1e-9 * np.linalg.norm(p):
        raise ValueError("the axis points lie on one line")
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    return np.stack([x, y, z])


@dataclass
class LocalFrameResult:
    recon: Reconstruction
    transform: Similarity
    method: str
    report: dict = field(default_factory=dict)


def local_frame(recon: Reconstruction, obs: list[ControlObservation], distances: list[dict],
                origin: str | None = None, x_axis: str | None = None, plane: str | None = None,
                up: str = "cameras", local_control: dict[str, np.ndarray] | None = None) -> LocalFrameResult:
    """Scale, level and place an unreferenced model; see the module notes."""
    pts = {n: v[0] for n, v in triangulate_points(recon, obs).items()}
    rep: dict = {"targets_triangulated": len(pts)}
    method = "local"
    ctrl = {n: np.asarray(x, float) for n, x in (local_control or {}).items() if n in pts}
    if len(ctrl) >= 3:
        names = sorted(ctrl)
        sim = umeyama(np.array([pts[n] for n in names]), np.array([ctrl[n] for n in names]))
        method = "local_control"
        res = sim.apply(np.array([pts[n] for n in names])) - np.array([ctrl[n] for n in names])
        rep["control_residuals"] = [{"name": n, "dx": float(r[0]), "dy": float(r[1]), "dz": float(r[2])}
                                    for n, r in zip(names, res)]
    else:
        s, rows = scale_from_distances(pts, distances)
        if s is None:
            s = 1.0
            rep["warning"] = "no known distance was measured: the model is not to scale"
            method = "local_unscaled"
        rep["scale"] = s
        center = np.median(recon.points, axis=0) if len(recon.points) else np.zeros(3)
        named = [origin, x_axis, plane]
        if all(named):
            missing = [n for n in named if n not in pts]
            if missing:
                raise ValueError(f"axis points not measured in two or more images: {', '.join(missing)}")
            R = axes_rotation(pts[origin], pts[x_axis], pts[plane])
            t = -s * R @ pts[origin]
            rep["axes"] = {"origin": origin, "x_axis": x_axis, "plane": plane}
        else:
            if any(named):
                raise ValueError("scale.origin, scale.x_axis and scale.plane go together; set all three")
            R = _rotation_to_z(camera_up(recon)) if up == "cameras" else np.eye(3)
            low = np.percentile(recon.points @ R.T, 2, axis=0)[2] if len(recon.points) else 0.0
            c = R @ center
            t = -s * np.array([c[0], c[1], low])
            rep["axes"] = {"up": up}
        sim = Similarity(s, R, t)
    out = recon.transform(sim.s, sim.R, sim.t, Frame(None, (0.0, 0.0, 0.0)))
    moved = {n: sim.apply(x.reshape(1, 3))[0] for n, x in pts.items()}
    rows = distance_rows(moved, distances)
    rep["method"] = method
    rep["distances"] = rows
    rep["scale_stats"] = distance_stats(rows, False)
    rep["check_stats"] = distance_stats(rows, True)
    rep["points"] = {n: [float(v) for v in x] for n, x in sorted(moved.items())}
    return LocalFrameResult(out, sim, method, rep)


def check_distances(recon: Reconstruction, obs: list[ControlObservation], distances: list[dict]) -> dict:
    """Known distances measured in a model that is already referenced (all act as checks)."""
    pts = {n: v[0] for n, v in triangulate_points(recon, obs).items()}
    rows = distance_rows(pts, [{**d, "check": True} for d in distances])
    return {"distances": rows, "check_stats": distance_stats(rows, True)}

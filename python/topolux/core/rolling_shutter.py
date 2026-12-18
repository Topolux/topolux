"""Rolling shutter: sensor readout times of known cameras and the motion model.

A rolling shutter exposes the image row by row. A camera that moves during
the readout sees each row from a slightly different place and direction,
which bends straight lines and shifts points by up to several pixels on a
fast drone. Topolux models the motion during the readout of each photo with
an angular velocity and a velocity, both in the camera frame (Vautherin et
al. 2016, "Photogrammetric accuracy and modeling of rolling shutter
cameras", ISPRS Annals III-3). A point in camera coordinates is

    x = (I + s [omega]x) (R X + t - s v),   s = readout (row / height - 0.5),

so ``R``, ``t`` hold the pose at the middle of the readout and ``s`` is the
time of the row relative to it. The bundle adjustment estimates the motion
of every photo; orthophotos and checkpoints use the same model.

Readout times come from the table below (measured values from the cited
sources) or from the project settings. A camera that is not in the table is
not corrected unless a readout time is set.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

_PIX4D = "Pix4D, rolling shutter correction (support article)"
_VAUTHERIN = "Vautherin et al. 2016, ISPRS Annals III-3, table 1"
_PIXPRO = "pix-pro.com rolling shutter measurements"
_MECH = "mechanical (leaf) shutter"


@dataclass(frozen=True)
class Shutter:
    """Shutter of one camera model."""

    model: str
    rolling: bool
    readout_ms: float | None  # None: rolling, but no measured readout time
    source: str
    note: str = ""


# EXIF model name (upper case, spaces removed) -> shutter
KNOWN: dict[str, Shutter] = {s.model.upper().replace(" ", ""): s for s in [
    Shutter("FC200", True, 74.0, _VAUTHERIN, "DJI Phantom 2 Vision+"),
    Shutter("FC300C", True, 33.0, _PIX4D, "DJI Phantom 3 Standard"),
    Shutter("FC300S", True, 33.0, _PIX4D, "DJI Phantom 3 Advanced"),
    Shutter("FC300X", True, 33.0, _PIX4D, "DJI Phantom 3 Professional"),
    Shutter("FC330", True, 33.0, _PIX4D, "DJI Phantom 4"),
    Shutter("FC350", True, 33.0, _PIX4D, "DJI Inspire 1, Zenmuse X3"),
    Shutter("FC550", True, 47.0, _PIX4D, "DJI Inspire 1, Zenmuse X5"),
    Shutter("L1D-20c", True, 51.0, _PIXPRO, "DJI Mavic 2 Pro"),
    Shutter("L2D-20c", True, 16.0, _PIXPRO, "DJI Mavic 3, 3 Classic, 3 Pro"),
    Shutter("HERO4 Black", True, 30.0, _VAUTHERIN, "GoPro Hero 4 Black"),
    Shutter("FC3411", True, None, "Bruno and Forlani 2023, Remote Sensing 15, 2391", "DJI Air 2S"),
    Shutter("FC7103", True, None, "Bruno and Forlani 2023, Remote Sensing 15, 2391", "DJI Mavic Mini"),
    Shutter("FC6310", False, None, _MECH, "DJI Phantom 4 Pro (41 ms in electronic shutter mode)"),
    Shutter("FC6310S", False, None, _MECH, "DJI Phantom 4 Pro V2 (41 ms in electronic shutter mode)"),
    Shutter("FC6310R", False, None, _MECH, "DJI Phantom 4 RTK"),
    Shutter("ZenmuseP1", False, None, _MECH, "DJI Zenmuse P1"),
    Shutter("M3E", False, None, _MECH, "DJI Mavic 3 Enterprise"),
    Shutter("Canon PowerShot S110", False, None, _VAUTHERIN, "senseFly eBee"),
]}


def _key(model: str) -> str:
    return re.sub(r"\s+", "", str(model or "")).upper()


def lookup(make: str = "", model: str = "") -> Shutter | None:
    """Shutter of a camera from its EXIF make and model (also accepts "make model" labels)."""
    model = str(model or "")
    tail = model.split(None, 1)[-1] if " " in model.strip() else model  # "DJI FC550" -> "FC550"
    for cand in (model, f"{make} {model}", model.replace(make or "", "", 1), tail):
        s = KNOWN.get(_key(cand))
        if s is not None:
            return s
    return None


@dataclass
class Readout:
    """Readout time used for one camera and why."""

    seconds: float
    reason: str
    source: str = ""

    @property
    def ms(self) -> float:
        return 1000.0 * self.seconds


def resolve(make: str = "", model: str = "", mode: bool | str = "auto", readout_ms: float | None = None) -> Readout:
    """Readout time of a camera for the correction (0 = not corrected).

    ``mode`` is "auto" (corrected when the table knows a rolling readout
    time), True (also corrected with ``readout_ms`` alone) or False.
    ``readout_ms`` set in the project overrides the table.
    """
    if mode is False or mode == "false":
        return Readout(0.0, "switched off in the project")
    if readout_ms is not None:
        if readout_ms <= 0:
            return Readout(0.0, "readout time 0 set in the project")
        return Readout(readout_ms / 1000.0, "readout time set in the project", "project")
    s = lookup(make, model)
    name = " ".join(x for x in (make, model) if x) or "this camera"
    if s is None:
        return Readout(0.0, f"{name} is not in the camera table; set adjust.readout_ms to correct it")
    if not s.rolling:
        return Readout(0.0, f"{name} has a global or mechanical shutter", s.source)
    if s.readout_ms is None:
        return Readout(0.0, f"{name} has a rolling shutter of unknown readout time; set adjust.readout_ms",
                       s.source)
    return Readout(s.readout_ms / 1000.0, f"known rolling shutter camera ({s.note})", s.source)


# --------------------------------------------------------------------------
# the motion model


def row_time(v, height: float, readout: float):
    """Time of image row ``v`` (pixels, COLMAP convention) relative to the middle of the readout (s)."""
    return np.asarray(readout, float) * (np.asarray(v, float) / np.asarray(height, float) - 0.5)


def apply_motion(xc, motion, s):
    """Camera coordinates ``xc`` (n, 3) moved to row time ``s`` (n,): (I + s [omega]x) (xc - s v)."""
    xc = np.asarray(xc, float)
    m = np.asarray(motion, float).reshape(-1, 6)
    s = np.asarray(s, float).reshape(-1, 1)
    z = xc - s * m[:, 3:]
    return z + np.cross(s * m[:, :3], z)


def view_at(R, t, motion, s):
    """Linear camera (A R, A (t - s v)) of the row at time ``s``, A = I + s [omega]x.

    The pair maps world points to camera coordinates like a pose, so DLT
    triangulation and projection code can use it unchanged.
    """
    m = np.asarray(motion, float).reshape(6)
    w = s * m[:3]
    A = np.array([[1.0, -w[2], w[1]], [w[2], 1.0, -w[0]], [-w[1], w[0], 1.0]])
    return A @ np.asarray(R, float), A @ (np.asarray(t, float) - s * m[3:])


def pose_view(pose, camera, uv):
    """(R, t) of a pose for an image measurement ``uv``: the row's camera for a rolling shutter pose."""
    if not getattr(pose, "rolling", False):
        return pose.R, pose.t
    return view_at(pose.R, pose.t, pose.motion, row_time(float(uv[1]), camera.height, pose.readout))


def pose_project(P, pose, camera):
    """Pixels (n, 2) and depth of world points in a pose, with its rolling shutter motion when it has one."""
    if getattr(pose, "rolling", False):
        u, v, z = project(P, camera.brown, pose.R, pose.t, pose.motion, pose.readout, camera.height)
        return np.stack([u, v], axis=1), z
    from topolux.core.camera import project as cam_project

    return cam_project(np.asarray(P, float).reshape(-1, 3), pose.R, pose.t, camera.brown)


def project(P, brown, R, t, motion=None, readout: float = 0.0, height: float = 0.0, iterations: int = 3):
    """Pixel coordinates (u, v) and depth of world points with the rolling shutter model.

    The row of each point is found by fixed-point iteration (the row time
    changes the row by a small fraction of itself, so a few steps suffice).
    Points behind the camera get NaN.
    """
    from topolux.core.camera import beyond_fold, distort

    P = np.asarray(P, float).reshape(-1, 3)
    b = np.asarray(brown, float)
    xc0 = P @ np.asarray(R, float).T + np.asarray(t, float)
    moving = motion is not None and readout > 0 and height > 0 and np.any(np.asarray(motion) != 0)
    s = np.zeros(len(P))
    for it in range(iterations + 1 if moving else 1):
        xc = apply_motion(xc0, motion, s) if moving else xc0
        z = xc[:, 2]
        zs = np.where(z > 0, z, 1.0)
        xn = xc[:, :2] / zs[:, None]
        xd = distort(xn, b)
        u = b[0] * xd[:, 0] + b[2]
        v = b[1] * xd[:, 1] + b[3]
        fold = beyond_fold(xn, b)
        u[fold] = np.nan
        v[fold] = np.nan
        if moving and it < iterations:
            s = row_time(np.where(np.isfinite(v), v, height / 2), height, readout)
    bad = z <= 0
    u[bad] = np.nan
    v[bad] = np.nan
    return u, v, z


def shift_px(P, brown, R, t, motion, readout: float, height: float) -> np.ndarray:
    """Image displacement (px) of world points caused by the motion during the readout."""
    u0, v0, _ = project(P, brown, R, t)
    u1, v1, _ = project(P, brown, R, t, motion, readout, height)
    return np.hypot(u1 - u0, v1 - v0)


__all__ = ["KNOWN", "Readout", "Shutter", "apply_motion", "lookup", "pose_project", "pose_view", "project",
           "resolve", "row_time", "shift_px", "view_at"]

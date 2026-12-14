"""Lever arm and timing offset of GNSS camera positions.

An RTK/PPK position belongs to the antenna at the time the receiver stamped
the photo. Two systematic errors then remain between a position ``P`` and the
camera centre ``C``:

* the lever arm ``L``: the antenna sits away from the camera, ``A = C + R^T L``
  with ``L`` in the camera frame;
* a timing offset ``dt``: the stamp is late or early, so ``P`` lies ``v dt``
  along the flight path (``v`` the ground speed).

With the cameras oriented independently of the positions (by GCPs, or by
the tie points under loosely weighted positions), the remaining differences
``e = P - A`` follow ``e = R^T dL - v dt``, a small weighted least-squares
problem in four unknowns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_GAP_S = 5.0  # photos further apart in time give no speed


def prior_velocities(times, xyz, max_gap_s: float = MAX_GAP_S) -> np.ndarray:
    """Ground speed (m/s) of each camera from the positions of the photos taken just before and after.

    ``times`` (N,) in seconds with NaN where unknown, ``xyz`` (N, 3) with NaN
    rows where no position exists. Rows without a usable neighbour are NaN.
    """
    times = np.asarray(times, float)
    xyz = np.asarray(xyz, float)
    v = np.full((len(times), 3), np.nan)
    ok = np.isfinite(times) & np.isfinite(xyz).all(axis=1)
    idx = np.flatnonzero(ok)
    if len(idx) < 2:
        return v
    idx = idx[np.argsort(times[idx], kind="stable")]
    for n, k in enumerate(idx):
        prev = idx[n - 1] if n > 0 else None
        nxt = idx[n + 1] if n + 1 < len(idx) else None
        good = [j for j in (prev, nxt) if j is not None and 0 < abs(times[j] - times[k]) <= max_gap_s]
        if len(good) == 2:
            a, b = good
        elif len(good) == 1:
            a, b = (good[0], k) if times[good[0]] < times[k] else (k, good[0])
        else:
            continue
        v[k] = (xyz[b] - xyz[a]) / (times[b] - times[a])
    return v


MAX_CORRELATION = 0.9  # lever arm axes correlated more strongly with the timing offset stay fixed


@dataclass
class OffsetFit:
    d_lever: np.ndarray  # (3,) correction of the lever arm (camera frame, m); 0 on fixed axes
    d_time: float  # correction of the timing offset (s): positions belong dt later
    lever_sigma: np.ndarray  # (3,), NaN on fixed axes
    time_sigma: float
    images: int
    rms: float  # weighted RMS of the remaining differences (m)
    lever_axes: tuple[bool, bool, bool]  # axes that were solved
    correlated: tuple[int, ...] = ()  # axes left fixed because they move like the timing offset


def _solve(A, b, w):
    Aw, bw = A * w[:, None], b * w
    N = Aw.T @ Aw
    if np.linalg.cond(N) > 1e10:
        return None
    x = np.linalg.solve(N, Aw.T @ bw)
    r = bw - Aw @ x
    dof = max(1, len(bw) - A.shape[1])
    s0 = float(np.sqrt(r @ r / dof))
    cov = np.linalg.inv(N) * max(1.0, s0) ** 2
    return x, cov


def fit_offsets(R, antennas, priors, sigma, velocity, lever=True, timing: bool = True) -> OffsetFit | None:
    """Least-squares lever arm and timing corrections from ``priors - antennas``.

    ``R`` (N, 3, 3) world-to-camera rotations, ``antennas`` the antenna
    positions with the current lever arm, ``priors`` and ``sigma`` (N, 3) with
    NaN where unused, ``velocity`` (N, 3). ``lever`` is a bool or three bools
    choosing the camera axes to solve. A lever arm axis that moves the antenna
    like the timing offset does (along the flight lines) cannot be told apart
    from it and stays fixed. Returns None when nothing can be solved.
    """
    axes = [bool(lever)] * 3 if isinstance(lever, (bool, np.bool_)) else [bool(a) for a in lever]
    R = np.asarray(R, float)
    e = np.asarray(priors, float) - np.asarray(antennas, float)
    sig = np.asarray(sigma, float)
    vel = np.asarray(velocity, float)
    use = np.isfinite(e).all(axis=1) & np.isfinite(sig).all(axis=1) & (sig > 0).all(axis=1)
    if timing:
        use &= np.isfinite(vel).all(axis=1)
    k = np.flatnonzero(use)
    b = e[k].ravel()
    w = (1.0 / sig[k]).ravel()
    RT = np.transpose(R[k], (0, 2, 1))  # (n, 3, 3): world from camera
    correlated: list[int] = []
    while True:
        cols = [RT[:, :, a].reshape(-1) for a in range(3) if axes[a]]
        if timing:
            cols.append(-vel[k].ravel())
        if not cols or len(b) < len(cols) + 3:
            return None
        A = np.stack(cols, axis=1)
        sol = _solve(A, b, w)
        if sol is None:
            return None
        x, cov = sol
        if not (timing and any(axes)):
            break
        sd = np.sqrt(np.diag(cov))
        corr = cov[:-1, -1] / (sd[:-1] * sd[-1])
        worst = int(np.argmax(np.abs(corr)))
        if abs(corr[worst]) <= MAX_CORRELATION:
            break
        ax = [a for a in range(3) if axes[a]][worst]
        axes[ax] = False
        correlated.append(ax)
    sd = np.sqrt(np.diag(cov))
    d_lever = np.zeros(3)
    lever_sigma = np.full(3, np.nan)
    n = 0
    for a in range(3):
        if axes[a]:
            d_lever[a], lever_sigma[a] = x[n], sd[n]
            n += 1
    d_time = float(x[-1]) if timing else 0.0
    time_sigma = float(sd[-1]) if timing else float("nan")
    res = (b - A @ x).reshape(-1, 3)
    return OffsetFit(d_lever, d_time, lever_sigma, time_sigma, int(len(k)),
                     float(np.sqrt(np.mean(np.sum(res * res, axis=1)))), tuple(axes), tuple(correlated))

"""NumPy bundle adjustment (reference implementation for small problems).

Same model and Levenberg-Marquardt strategy as the compiled solver, with
central-difference Jacobians and a dense reduced camera system.
"""

from __future__ import annotations

import time

import numpy as np

from topolux.ba.problem import BundleOptions, BundleProblem

_MIN_DIAG = 1e-6
_MAX_DIAG = 1e32
_MAX_REDUCED = 6000


def _rodrigues(w: np.ndarray) -> np.ndarray:
    th2 = np.sum(w * w, axis=1)
    small = th2 < 1e-24
    th = np.sqrt(np.where(small, 1.0, th2))
    a = np.where(small, 1.0, np.sin(th) / th)
    b = np.where(small, 0.5, (1 - np.cos(th)) / np.where(small, 1.0, th2))
    K = np.zeros((len(w), 3, 3))
    K[:, 0, 1], K[:, 0, 2] = -w[:, 2], w[:, 1]
    K[:, 1, 0], K[:, 1, 2] = w[:, 2], -w[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -w[:, 1], w[:, 0]
    return np.eye(3) + a[:, None, None] * K + b[:, None, None] * (K @ K)


def _rot_log(R: np.ndarray) -> np.ndarray:
    """Rotation vectors of (n, 3, 3) rotations (inverse of :func:`_rodrigues`)."""
    c = np.clip(0.5 * (np.trace(R, axis1=1, axis2=2) - 1.0), -1.0, 1.0)
    th = np.arccos(c)
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], axis=1)
    k = np.where(th < 1e-8, 0.5, th / (2 * np.sin(np.where(th < 1e-8, 1.0, th))))
    return k[:, None] * v


def _project(R, t, f, k456, X, w, dt, motion=None, s=None, Rs=None, ts=None, ws=None, dts=None):
    """Vectorized projection; all inputs have a leading observation axis.

    ``Rs``, ``ts`` (with the increments ``ws``, ``dts``) move the frame
    coordinates into a rig sensor: x = R_s (R X + t) + t_s. ``motion``
    (angular velocity, then velocity, both in the camera frame) and the row
    time ``s`` give the rolling shutter model x = (I + s [omega]x) (x0 - s v).
    """
    y = np.einsum("nij,nj->ni", R, X)
    xc = y + np.cross(w, y) + t + dt
    if Rs is not None:
        y = np.einsum("nij,nj->ni", Rs, xc)
        xc = y + np.cross(ws, y) + ts + dts
    if motion is not None:
        z = xc - s[:, None] * motion[:, 3:]
        xc = z + np.cross(s[:, None] * motion[:, :3], z)
    z = xc[:, 2]
    zs = np.where(z > 1e-9, z, 1.0)
    xn, yn = xc[:, 0] / zs, xc[:, 1] / zs
    r2 = xn * xn + yn * yn
    r4, r6 = r2 * r2, r2 * r2 * r2
    num = 1 + f[:, 4] * r2 + f[:, 5] * r4 + f[:, 8] * r6
    radial = num / (1 + k456[:, 0] * r2 + k456[:, 1] * r4 + k456[:, 2] * r6)
    xy = xn * yn
    xd = xn * radial + 2 * f[:, 6] * xy + f[:, 7] * (r2 + 2 * xn * xn)
    yd = yn * radial + f[:, 6] * (r2 + 2 * yn * yn) + 2 * f[:, 7] * xy
    return np.stack([f[:, 0] * xd + f[:, 2], f[:, 1] * yd + f[:, 3]], axis=1), z > 1e-9


def _huber(z, k):
    if k <= 0:
        return z, np.ones_like(z)
    s = np.sqrt(z)
    big = z > k * k
    rho = np.where(big, 2 * k * s - k * k, z)
    w = np.where(big, k / np.maximum(s, 1e-300), 1.0)
    return rho, w


class _Lin:
    pass


class _Solver:
    def __init__(self, p: BundleProblem, o: BundleOptions):
        self.p, self.o = p, o
        self.N, self.C, self.P, self.M = p.sizes
        self.pd = pd = p.pose_dim
        self.sd = sd = p.sensor_dim
        self.NS = p.n_sensor_blocks
        self.rs = bool(np.any(p.obs_time != 0)) or pd == 12
        self.n_red = pd * self.N + 9 * self.C + sd * self.NS
        if self.n_red > _MAX_REDUCED:
            raise ValueError(f"the NumPy bundle adjustment is limited to {_MAX_REDUCED} camera parameters; "
                             "install the compiled core for larger problems")
        cam = p.obs_cam()
        sn = p.obs_sensor
        self.rig = len(p.sensor_R) > 0
        self.sensor = sn
        has = sn >= 0
        # reduced column index of the camera-side parameters of each observation;
        # observations of the reference camera point their sensor columns at a
        # spare row (index n_red) that is dropped
        cols = [pd * p.obs_pose[:, None] + np.arange(pd), pd * self.N + 9 * cam[:, None] + np.arange(9)]
        if sd:
            so = pd * self.N + 9 * self.C
            cols.append(np.where(has[:, None], so + sd * np.maximum(sn, 0)[:, None] + np.arange(sd), self.n_red))
        self.cols = np.concatenate(cols, axis=1)
        pose_free = p.pose_free[p.obs_pose]
        if pd == 12:
            pose_free = np.concatenate([pose_free, p.motion_free[p.obs_pose]], axis=1)
        parts = [pose_free, p.intr_free[cam]]
        if sd:
            parts.append(np.where(has[:, None], p.sensor_free[np.maximum(sn, 0)], 0))
        parts.append(np.repeat(p.point_free[p.obs_point, None], 3, axis=1))
        self.free = np.concatenate(parts, axis=1).astype(bool)
        self.cam = cam
        self.K = pd + 9 + sd + 3  # derivative columns per observation: pose (and motion), intrinsics, sensor, point

    # -- evaluation -------------------------------------------------------
    def _sensor_arrays(self, sR, st):
        """Per-observation sensor rotation and offset (identity for the reference camera)."""
        if not self.rig:
            return None, None
        has = self.sensor >= 0
        s = np.maximum(self.sensor, 0)
        Rs = np.where(has[:, None, None], sR[s], np.eye(3))
        ts = np.where(has[:, None], st[s], 0.0)
        return Rs, ts

    def _obs_eval(self, R, t, intr, X, motion, delta=None, sR=None, st=None):
        p, pd, sd = self.p, self.pd, self.sd
        sR = p.sensor_R if sR is None else sR
        st = p.sensor_t if st is None else st
        Ri, ti = R[p.obs_pose], t[p.obs_pose]
        f = intr[self.cam, :9]
        k456 = intr[self.cam, 9:12]
        Xj = X[p.obs_point]
        mo = motion[p.obs_pose] if self.rs else None
        w = np.zeros((self.M, 3))
        dt = np.zeros((self.M, 3))
        ws = np.zeros((self.M, 3))
        dts = np.zeros((self.M, 3))
        if delta is not None:
            w, dt, f = delta[:, :3], delta[:, 3:6], f + delta[:, pd:pd + 9]
            Xj = Xj + delta[:, pd + 9 + sd:pd + 12 + sd]
            if pd == 12:
                mo = mo + delta[:, 6:12]
            if sd:
                ws, dts = delta[:, pd + 9:pd + 12], delta[:, pd + 12:pd + 15]
        Rs, ts = self._sensor_arrays(sR, st)
        uv, ok = _project(Ri, ti, f, k456, Xj, w, dt, mo, p.obs_time, Rs, ts, ws, dts)
        r = (uv - p.obs_uv) / p.obs_sigma[:, None]
        return r, ok

    def _sensor_prior(self, sR, st):
        """Residuals of the sensor priors (rotation vector of R_s R0^T, offset change) over their sigmas."""
        p = self.p
        rot = _rot_log(sR @ np.transpose(p.sensor_prior_R, (0, 2, 1))) if len(sR) else np.zeros((0, 3))
        r = np.concatenate([rot, st - p.sensor_prior_t], axis=1) / p.sensor_sigma
        use = np.isfinite(r) & p.sensor_free.astype(bool) & (p.sensor_sigma > 0)
        return np.where(use, r, 0.0), use

    def cost(self, R, t, intr, X, motion, sR=None, st=None) -> float:
        p = self.p
        sR = p.sensor_R if sR is None else sR
        st = p.sensor_t if st is None else st
        r, ok = self._obs_eval(R, t, intr, X, motion, sR=sR, st=st)
        rho, _ = _huber(np.sum(r * r, axis=1), self.o.huber)
        c = 0.5 * np.sum(rho[ok])
        C = -np.einsum("nji,nj->ni", R, t - p.lever_arm)
        rc = (C - p.center_prior) / p.center_sigma
        c += 0.5 * np.nansum(rc * rc)
        rx = (X - p.point_prior) / p.point_sigma
        c += 0.5 * np.nansum(rx * rx)
        if self.pd == 12:
            rm = (motion - p.motion_prior) / p.motion_sigma
            c += 0.5 * np.nansum(np.where(p.motion_free.astype(bool), rm * rm, 0.0))
        if self.sd:
            rs, _ = self._sensor_prior(sR, st)
            c += 0.5 * np.sum(rs * rs)
        return float(c)

    def _jacobian(self):
        p = self.p
        K, pd = self.K, self.pd
        base = np.zeros((self.M, K))
        vals = np.concatenate([np.zeros((self.M, pd)), p.intr[self.cam, :9], np.zeros((self.M, self.sd)),
                               p.X[p.obs_point]], axis=1)
        h = 1e-6 * np.maximum(1.0, np.abs(vals))
        h[:, 6:pd] = 1e-4  # motion: the residual is nearly linear in it and its effect is small
        r0, ok = self._obs_eval(p.R, p.t, p.intr, p.X, p.motion)
        J = np.zeros((self.M, 2, K))
        for k in range(K):
            d = base.copy()
            d[:, k] = h[:, k]
            rp, _ = self._obs_eval(p.R, p.t, p.intr, p.X, p.motion, d)
            d[:, k] = -h[:, k]
            rm, _ = self._obs_eval(p.R, p.t, p.intr, p.X, p.motion, d)
            J[:, :, k] = (rp - rm) / (2 * h[:, k, None])
        J *= self.free[:, None, :]
        z = np.sum(r0 * r0, axis=1)
        _, wt = _huber(z, self.o.huber)
        sw = np.sqrt(wt)
        r = r0 * sw[:, None]
        J = J * sw[:, None, None]
        r[~ok] = 0
        J[~ok] = 0
        return r, J

    def _center_prior_terms(self):
        """Residuals and 6-column Jacobians of the camera position priors."""
        p = self.p
        R, t = p.R, p.t - p.lever_arm  # the prior holds the antenna, -R^T (t - L)
        C = -np.einsum("nji,nj->ni", R, t)
        r = (C - p.center_prior) / p.center_sigma
        J = np.zeros((self.N, 3, 6))
        # dC/dw = -R^T [t]x ... evaluated numerically for clarity
        for k in range(6):
            for sgn in (1, -1):
                d = np.zeros((self.N, 6))
                d[:, k] = sgn * 1e-6
                Rk = _rodrigues(d[:, :3]) @ R
                tk = t + d[:, 3:]
                Ck = -np.einsum("nji,nj->ni", Rk, tk)
                J[:, :, k] += sgn * (Ck - C) / (2e-6)
        J /= p.center_sigma[:, :, None]
        J *= p.pose_free[:, None, :].astype(bool)
        use = np.isfinite(r)
        r = np.where(use, r, 0.0)
        J = np.where(use[:, :, None], J, 0.0)
        if self.pd == 12:
            J = np.concatenate([J, np.zeros((self.N, 3, 6))], axis=2)
        return r, J

    def linearize(self):
        p = self.p
        r, J = self._jacobian()
        L = _Lin()
        n, pd, sd = self.n_red, self.pd, self.sd
        Jc, Jx = J[:, :, :pd + 9 + sd], J[:, :, pd + 9 + sd:]
        U = np.zeros((n + 1, n + 1))  # the last row takes the unused sensor columns
        Ublk = np.einsum("mki,mkj->mij", Jc, Jc)
        np.add.at(U, (self.cols[:, :, None], self.cols[:, None, :]), Ublk)
        gc = np.zeros(n + 1)
        np.add.at(gc, self.cols, np.einsum("mki,mk->mi", Jc, r))
        U, gc = U[:n, :n].copy(), gc[:n].copy()
        if sd:  # sensor priors (identity Jacobian of the rotation vector)
            rs, use = self._sensor_prior(p.sensor_R, p.sensor_t)
            sg = np.where(use, p.sensor_sigma, 1.0)
            idx = (pd * self.N + 9 * self.C + sd * np.arange(self.NS)[:, None] + np.arange(sd)).ravel()
            U[idx, idx] += np.where(use, 1.0 / sg**2, 0.0).ravel()
            gc[idx] += np.where(use, rs / sg, 0.0).ravel()
        rc, Jp = self._center_prior_terms()
        pc = pd * np.arange(self.N)[:, None] + np.arange(pd)
        np.add.at(U, (pc[:, :, None], pc[:, None, :]), np.einsum("nki,nkj->nij", Jp, Jp))
        np.add.at(gc, pc, np.einsum("nki,nk->ni", Jp, rc))
        if pd == 12:  # motion priors (diagonal)
            sg = p.motion_sigma
            use = np.isfinite(sg) & (sg > 0) & p.motion_free.astype(bool)
            inv2 = np.where(use, 1.0 / np.where(use, sg, 1.0) ** 2, 0.0)
            idx = (pd * np.arange(self.N)[:, None] + 6 + np.arange(6)).ravel()
            U[idx, idx] += inv2.ravel()
            gc[idx] += np.where(use, (p.motion - np.where(use, p.motion_prior, 0.0)) * inv2, 0.0).ravel()
        V = np.zeros((self.P, 3, 3))
        np.add.at(V, p.obs_point, np.einsum("mki,mkj->mij", Jx, Jx))
        gx = np.zeros((self.P, 3))
        np.add.at(gx, p.obs_point, np.einsum("mki,mk->mi", Jx, r))
        sg = p.point_sigma
        use = np.isfinite(sg) & (sg > 0) & p.point_free[:, None].astype(bool)
        inv2 = np.where(use, 1.0 / np.where(use, sg, 1.0) ** 2, 0.0)
        V[:, [0, 1, 2], [0, 1, 2]] += inv2
        gx += np.where(use, (p.X - np.where(use, p.point_prior, 0.0)) * inv2, 0.0)
        L.U, L.gc, L.V, L.gx = U, gc, V, gx
        L.W = np.einsum("mki,mkj->mij", Jc, Jx)  # (M, pd + 9 + sd, 3)
        L.diag = np.diag(U).copy()
        L.Dx = np.where(p.point_free[:, None].astype(bool), np.clip(np.diagonal(V, axis1=1, axis2=2),
                                                                     _MIN_DIAG, _MAX_DIAG), 0.0)
        L.gmax = max(np.max(np.abs(gc[L.diag > 0]), initial=0.0),
                     np.max(np.abs(gx[p.point_free.astype(bool)]), initial=0.0))
        return L

    def solve_step(self, L, lam):
        red = self.reduced(L, lam)
        if red is None:
            return None
        S, rhs, Vi = red
        p = self.p
        free_pt = p.point_free.astype(bool)
        d = L.diag
        on = d > 0
        try:
            Lc = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            return None
        dc = np.linalg.solve(Lc.T, np.linalg.solve(Lc, rhs))
        # back substitution
        rx = -L.gx.copy()
        np.add.at(rx, p.obs_point, -np.einsum("mij,mi->mj", L.W, np.r_[dc, 0.0][self.cols]))
        dx = np.einsum("pij,pj->pi", Vi, rx)
        dx[~free_pt] = 0
        Dc = np.where(on, np.clip(d, _MIN_DIAG, _MAX_DIAG), 0.0)
        pred = 0.5 * (np.sum(-L.gc * dc * on) + lam * np.sum(Dc * dc * dc)
                      + np.sum(-L.gx * dx) + lam * np.sum(L.Dx * dx * dx))
        return dc, dx, pred

    def reduced(self, L, lam, ridge: float = 0.0):
        """Reduced camera system (points eliminated) with damping ``lam``: S, right-hand side, V^-1.

        ``ridge`` (relative to the mean diagonal of each point block) makes the
        elimination work for points seen by too few rays.
        """
        p = self.p
        tr = np.trace(L.V, axis1=1, axis2=2) / 3.0
        free_pt = p.point_free.astype(bool) & ((lam > 0) | (tr > 0))
        Vd = L.V + np.einsum("pi,ij->pij", lam * L.Dx + ridge * tr[:, None], np.eye(3))
        Vd[~free_pt] = np.eye(3)
        try:
            Vi = np.linalg.inv(Vd)
        except np.linalg.LinAlgError:
            return None
        Vi[~free_pt] = 0.0
        T = np.einsum("mij,mjk->mik", L.W, Vi[p.obs_point])  # W V^-1 per observation
        n = self.n_red
        S = np.zeros((n + 1, n + 1))
        S[:n, :n] = L.U
        rhs = np.r_[-L.gc, 0.0]
        np.add.at(rhs, self.cols, np.einsum("mij,mj->mi", T, L.gx[p.obs_point]))
        # pairs of observations of the same point
        order = np.argsort(p.obs_point, kind="stable")
        pts = p.obs_point[order]
        starts = np.flatnonzero(np.r_[True, pts[1:] != pts[:-1]])
        lengths = np.diff(np.r_[starts, len(pts)])
        for ln in np.unique(lengths):
            grp = starts[lengths == ln]
            idx = order[grp[:, None] + np.arange(ln)]  # (G, ln)
            a = idx[:, :, None].repeat(ln, 2).reshape(-1)
            b = idx[:, None, :].repeat(ln, 1).reshape(-1)
            blk = np.einsum("pij,pkj->pik", T[a], L.W[b])
            np.add.at(S, (self.cols[a][:, :, None], self.cols[b][:, None, :]), -blk)
        S, rhs = S[:n, :n].copy(), rhs[:n].copy()
        d = L.diag
        on = d > 0
        S[np.flatnonzero(on), np.flatnonzero(on)] += lam * np.clip(d[on], _MIN_DIAG, _MAX_DIAG)
        off = np.flatnonzero(~on)
        S[off, :] = 0
        S[:, off] = 0
        S[off, off] = 1.0
        rhs[off] = 0.0
        return S, rhs, Vi

    def apply(self, dc, dx):
        p, pd = self.p, self.pd
        pose = dc[: pd * self.N].reshape(self.N, pd)
        R = _rodrigues(pose[:, :3]) @ p.R
        t = p.t + pose[:, 3:6]
        motion = p.motion + pose[:, 6:12] if pd == 12 else p.motion
        intr = p.intr.copy()
        o = pd * self.N
        intr[:, :9] += dc[o:o + 9 * self.C].reshape(self.C, 9)
        sR, st = p.sensor_R, p.sensor_t
        if self.sd:
            d = dc[o + 9 * self.C:].reshape(self.NS, 6)
            sR = _rodrigues(d[:, :3]) @ p.sensor_R
            st = p.sensor_t + d[:, 3:]
        return R, t, intr, p.X + dx, motion, sR, st

    def run(self):
        p, o = self.p, self.o
        t0 = time.perf_counter()
        lam, nu = 1e-4, 2.0
        cost = self.cost(p.R, p.t, p.intr, p.X, p.motion)
        s = {"initial_cost": cost, "iterations": 0, "accepted": 0, "reduced_dim": self.n_red,
             "linear_iterations": 0, "solver": "dense_schur", "termination": "max_iterations", "trace": []}
        L = None
        for it in range(o.max_iterations):
            if L is None:
                L = self.linearize()
            if L.gmax <= 1e-12:
                s["termination"] = "gradient_tolerance"
                break
            step = self.solve_step(L, lam)
            s["iterations"] += 1
            rec = {"iteration": it, "cost": cost, "lambda": lam, "step_norm": 0.0, "linear_iterations": 0,
                   "accepted": False}
            if step is None:
                lam *= nu
                nu *= 2
                s["trace"].append(rec)
                continue
            dc, dx, pred = step
            norm = float(np.sqrt(np.sum(dc * dc) + np.sum(dx * dx)))
            rec["step_norm"] = norm
            pn = float(np.sqrt(np.sum(p.t**2) + np.sum(p.intr[:, :9] ** 2) + np.sum(p.X**2)
                               + (np.sum(p.sensor_t**2) if self.sd else 0.0)))
            if norm <= o.parameter_tolerance * (pn + o.parameter_tolerance):
                s["trace"].append(rec)
                s["termination"] = "parameter_tolerance"
                break
            R, t, intr, X, motion, sR, st = self.apply(dc, dx)
            new = self.cost(R, t, intr, X, motion, sR, st)
            rho = (cost - new) / pred if pred > 0 else -1.0
            if np.isfinite(new) and rho > 0:
                p.R[:], p.t[:], p.intr[:], p.X[:], p.motion[:] = R, t, intr, X, motion
                p.sensor_R[:], p.sensor_t[:] = sR, st
                rel = (cost - new) / max(cost, 1e-300)
                cost = new
                rec.update(cost=new, accepted=True)
                s["accepted"] += 1
                s["trace"].append(rec)
                lam = max(lam * max(1 / 3, 1 - (2 * rho - 1) ** 3), 1e-12)
                nu = 2.0
                L = None
                if rel < o.function_tolerance:
                    s["termination"] = "function_tolerance"
                    break
            else:
                s["trace"].append(rec)
                lam *= nu
                nu *= 2
                if lam > 1e16:
                    s["termination"] = "no_progress"
                    break
        s["final_cost"] = cost
        errors = reprojection_errors(p)
        s["skipped_observations"] = int(np.sum(~np.isfinite(errors)))
        s["seconds"] = time.perf_counter() - t0
        return s, errors


def reprojection_errors(p: BundleProblem) -> np.ndarray:
    cam = p.obs_cam()
    M = len(p.obs_pose)
    z = np.zeros((M, 3))
    Rs = ts = None
    if len(p.sensor_R):
        has = p.obs_sensor >= 0
        s = np.maximum(p.obs_sensor, 0)
        Rs = np.where(has[:, None, None], p.sensor_R[s], np.eye(3))
        ts = np.where(has[:, None], p.sensor_t[s], 0.0)
    uv, ok = _project(p.R[p.obs_pose], p.t[p.obs_pose], p.intr[cam, :9], p.intr[cam, 9:12], p.X[p.obs_point],
                      z, z, p.motion[p.obs_pose], p.obs_time, Rs, ts, z, z)
    e = np.linalg.norm(uv - p.obs_uv, axis=1)
    e[~ok] = np.nan
    return e


def covariance_columns(p: BundleProblem, o: BundleOptions, cols: np.ndarray) -> dict:
    """Columns of the inverse reduced camera system at the current parameters (see the compiled twin)."""
    sv = _Solver(p, o)
    L = sv.linearize()
    S, _, _ = sv.reduced(L, 0.0, ridge=1e-10)
    free = L.diag > 0
    rhs = np.zeros((sv.n_red, len(cols)))
    rhs[np.asarray(cols, int), np.arange(len(cols))] = 1.0
    solver = "dense_cholesky"
    try:
        Lc = np.linalg.cholesky(S)
        X = np.linalg.solve(Lc.T, np.linalg.solve(Lc, rhs))
    except np.linalg.LinAlgError:  # nearly singular: pseudo-inverse in the Jacobi-scaled frame
        d = np.where(np.diag(S) > 0, 1.0 / np.sqrt(np.abs(np.diag(S))), 0.0)
        X = d[:, None] * (np.linalg.pinv(S * d[:, None] * d[None, :], rcond=1e-12, hermitian=True) @ (d[:, None] * rhs))
        solver = "dense_pseudo_inverse"
    valid = int(np.sum(np.isfinite(reprojection_errors(p))))
    return {"columns": X.T.copy(), "free": free.astype(np.uint8), "cost": sv.cost(p.R, p.t, p.intr, p.X, p.motion),
            "valid_obs": valid, "linear_iterations": 0, "solver": solver, "ok": True}


def bundle_adjust(p: BundleProblem, o: BundleOptions):
    return _Solver(p, o).run()

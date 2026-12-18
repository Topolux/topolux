"""Bundle adjustment of a georeferenced reconstruction.

Builds a :class:`BundleProblem` from a :class:`Reconstruction`, camera
position priors (GNSS/RTK) and ground control points, runs the solver in
rounds that drop outlying observations and positions, and writes the
result back together with an accuracy report.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

import numpy as np

from topolux.ba import rig as barig
from topolux.ba.offsets import fit_offsets, prior_velocities
from topolux.ba.problem import INTRINSIC_NAMES, BundleOptions, BundleProblem, solve
from topolux.core import rolling_shutter
from topolux.core.camera import CAMERA_MODELS, from_brown
from topolux.core.events import report_progress
from topolux.core.model import Camera, ControlSet, Observations, Pose, Reconstruction
from topolux.georef import crs as crsmod
from topolux.georef.accuracy import residual_stats, summary
from topolux.georef.solve import check_control, log_control_check
from topolux.georef.triangulate import triangulate_control

log = logging.getLogger(__name__)

_GROUPS = {
    "f": ("fx", "fy"),
    "pp": ("cx", "cy"),
    "radial": ("k1", "k2", "k3"),
    "tangential": ("p1", "p2"),
    "all": INTRINSIC_NAMES,
    "none": (),
}


def intrinsic_mask(names) -> np.ndarray:
    """Free-flags of the nine intrinsics from names and groups (f, pp, radial, ...)."""
    free = set()
    for n in names:
        n = n.strip().lower()
        if n in _GROUPS:
            free.update(_GROUPS[n])
        elif n in INTRINSIC_NAMES:
            free.add(n)
        else:
            raise ValueError(f"unknown intrinsic parameter {n!r}; use {', '.join(INTRINSIC_NAMES)} or "
                             f"{', '.join(_GROUPS)}")
    return np.array([n in free for n in INTRINSIC_NAMES], np.uint8)


@dataclass
class AdjustSettings:
    refine_intrinsics: tuple[str, ...] = ("f", "pp", "k1", "k2", "k3", "p1", "p2")
    # True, False or "auto": leave consumer-grade GNSS positions out when at
    # least three GCPs fix the model (see positions_auto)
    use_positions: bool | str = "auto"
    observation_sigma_px: float = 1.0
    gcp_sigma_px: float = 0.5
    outlier_px: float = 4.0  # tie observations with a larger error are dropped between rounds
    position_outlier_sigma: float = 5.0  # positions further than this many sigma are switched off
    rounds: int = 2
    options: BundleOptions = field(default_factory=BundleOptions)
    # GNSS antenna offset from the camera centre in the camera frame (m)
    lever_arm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    estimate_lever_arm: bool = False
    estimate_time_offset: bool = False
    time_offset_s: float = 0.0  # timing offset already applied to the positions (for the report)
    precision: bool = True  # standard deviations of intrinsics and poses for the report
    # rolling shutter correction: "auto" (cameras known to read out row by row), True or False
    rolling_shutter: bool | str = "auto"
    readout_ms: float | None = None  # sensor readout time; overrides the camera table
    # camera rig ([rig] section of the project); photos carry their rig camera and frame in
    # meta["rig_sensor"] / meta["rig_frame"] from the import. None or mode "off": one pose per photo
    rig: object | None = None


@dataclass
class AdjustResult:
    recon: Reconstruction
    report: dict


@dataclass
class _Layout:
    image_ids: list[int]
    cam_ids: list[int]
    point_rows: np.ndarray  # recon point row of each problem point (-1 for control)
    obs_image: np.ndarray   # image id per observation
    obs_key: np.ndarray     # index of the keypoint in its image (-1 for control)
    gcp_names: list[str]
    gcp_first: int          # first problem point index of the GCPs
    center_prior: np.ndarray  # camera position priors for the report, also when not constrained
    center_sigma: np.ndarray
    velocity: np.ndarray | None = None  # ground speed per camera from the positions (m/s)
    readout: np.ndarray | None = None  # rolling shutter readout per pose (s); 0 = not corrected
    shutter: dict = field(default_factory=dict)  # rolling shutter summary for the report
    mtp_names: list[str] = field(default_factory=list)  # manual tie points, after the GCPs


def _upgrade_model(cam: Camera, brown: np.ndarray) -> Camera:
    """Camera in the smallest COLMAP model that holds the refined Brown vector."""
    b = np.asarray(brown, float)
    if np.any(b[8:12] != 0):
        model = "FULL_OPENCV"
    elif np.any(b[4:8] != 0) or b[0] != b[1]:
        model = "OPENCV"
    else:
        model = "PINHOLE"
    if CAMERA_MODELS[cam.model] == CAMERA_MODELS[model]:
        model = cam.model
    return Camera(cam.id, model, cam.width, cam.height, from_brown(model, b), cam.label)


def _control_in_frame(control: ControlSet, frame) -> dict[str, np.ndarray]:
    names = [n for n, p in control.points.items() if p.surveyed]
    if not names:
        return {}
    xyz = np.array([control.points[n].xyz for n in names])
    src = control.crs or frame.crs
    if src and frame.crs and src != frame.crs:
        xyz = crsmod.transform(xyz, src, frame.crs)
    return dict(zip(names, xyz - np.asarray(frame.offset)))


RTK_SIGMA_V = 0.3  # vertical camera position sigma (m) up to which positions count as RTK/PPK grade


def positions_auto(recon: Reconstruction, control: ControlSet | None) -> tuple[bool, str]:
    """Whether camera positions should constrain the adjustment when the setting is "auto".

    Consumer GNSS heights carry offsets of metres. Over nadir imagery the focal
    length and the flying height are nearly interchangeable, so such an
    offset bends the model (wrong focal length, heights off between the
    GCPs). With three or more GCPs the positions add nothing but that bias,
    so they are left out; RTK/PPK-grade positions are always used.
    """
    ids = recon.registered_ids
    priors = [recon.images[i].prior for i in ids if recon.images[i].prior is not None]
    if not priors:
        return False, "no camera positions"
    sig_v = float(np.median([p.sigma[2] for p in priors]))
    if sig_v <= RTK_SIGMA_V:
        return True, f"RTK/PPK-grade positions (median vertical sigma {sig_v:.2f} m)"
    names = {recon.images[i].name for i in ids}
    marked = []
    if control is not None:
        for n, pt in control.points.items():
            if pt.role == "gcp" and pt.surveyed and sum(o.image in names for o in control.observations_of(n)) >= 2:
                marked.append(n)
    n_gcp = len(marked)
    if n_gcp >= 3 and not _spread(recon, control, marked):
        return True, f"the {n_gcp} measured GCPs lie nearly on one line and do not fix the model's tilt"
    if n_gcp >= 3:
        return False, (f"{n_gcp} GCPs fix the model; positions with a vertical sigma of {sig_v:.2f} m "
                       "would bias it")
    return True, f"fewer than three measured GCPs ({n_gcp})"


SPREAD_MIN = 0.05  # smaller/larger horizontal extent of the GCPs below which they count as one line


def _spread(recon: Reconstruction, control: ControlSet, names: list[str]) -> bool:
    """Whether the GCPs span an area rather than a line (horizontal principal extents in the model frame)."""
    if not recon.frame.is_georeferenced:
        return True
    ctrl = _control_in_frame(control, recon.frame)
    xy = np.array([ctrl[n][:2] for n in names if n in ctrl], float)
    if len(xy) < 3 or not np.all(np.isfinite(xy)):
        return True
    sv = np.linalg.svd(xy - xy.mean(axis=0), compute_uv=False)
    return bool(sv[0] > 0 and sv[-1] / sv[0] >= SPREAD_MIN)


def build_problem(recon: Reconstruction, control: ControlSet | None, s: AdjustSettings,
                  position_inliers: dict[str, bool] | None = None):
    ids = recon.registered_ids
    pose_index = {iid: k for k, iid in enumerate(ids)}
    cam_ids = sorted({recon.images[i].camera_id for i in ids})
    cam_index = {c: k for k, c in enumerate(cam_ids)}
    R = np.array([recon.poses[i].R for i in ids])
    t = np.array([recon.poses[i].t for i in ids])
    intr = np.array([recon.cameras[c].brown for c in cam_ids])
    pose_cam = np.array([cam_index[recon.images[i].camera_id] for i in ids], np.int32)

    # tie point observations
    obs_pose, obs_row, obs_uv, obs_img, obs_key = [], [], [], [], []
    for iid in ids:
        o = recon.observations.get(iid)
        if o is None:
            continue
        keys = np.flatnonzero(o.point_ids >= 0)
        rows = recon.point_index(o.point_ids[keys])
        ok = rows >= 0
        keys, rows = keys[ok], rows[ok]
        obs_pose.append(np.full(len(keys), pose_index[iid], np.int32))
        obs_row.append(rows)
        obs_uv.append(o.xy[keys])
        obs_img.append(np.full(len(keys), iid, np.int64))
        obs_key.append(keys)
    cat = lambda xs, shape, dt: np.concatenate(xs) if xs else np.zeros(shape, dt)  # noqa: E731
    obs_pose = cat(obs_pose, 0, np.int32)
    obs_row = cat(obs_row, 0, np.int64)
    obs_uv = cat(obs_uv, (0, 2), float)
    obs_img = cat(obs_img, 0, np.int64)
    obs_key = cat(obs_key, 0, np.int64)
    # points seen at least twice
    counts = np.bincount(obs_row, minlength=len(recon.points))
    used_rows = np.flatnonzero(counts >= 2)
    remap = np.full(len(recon.points), -1, np.int64)
    remap[used_rows] = np.arange(len(used_rows))
    keep = remap[obs_row] >= 0
    obs_pose, obs_uv, obs_img, obs_key = obs_pose[keep], obs_uv[keep], obs_img[keep], obs_key[keep]
    obs_point = remap[obs_row[keep]].astype(np.int32)
    obs_sigma = np.full(len(obs_pose), s.observation_sigma_px)
    X = recon.points[used_rows]
    point_rows = used_rows.copy()

    # ground control points (role gcp) as points with a position prior, then manual tie points (mtp)
    # as points without one; both measured with the control point sigma
    gcp_names: list[str] = []
    mtp_names: list[str] = []
    gcp_first = len(X)
    point_prior = np.full((len(X), 3), np.nan)
    point_sigma = np.full((len(X), 3), np.nan)
    if control is not None and control.points:
        georef = recon.frame.is_georeferenced
        ctrl = _control_in_frame(control, recon.frame) if georef else {}
        tri = triangulate_control(recon, control)
        by_name = {recon.images[i].name: i for i in ids}
        extra_X, extra_prior, extra_sigma = [], [], []
        o_pose, o_point, o_uv, o_img = [], [], [], []
        roles = {"gcp": 0, "mtp": 1}
        order = sorted((n for n in tri if control.points[n].role in roles and (georef or control.points[n].role
                                                                                == "mtp")),
                       key=lambda n: (roles[control.points[n].role], n))
        for name in order:
            cp = control.points[name]
            j = gcp_first + len(extra_X)
            (gcp_names if cp.role == "gcp" else mtp_names).append(name)
            extra_X.append(tri[name][0])
            extra_prior.append(ctrl[name] if cp.role == "gcp" else np.full(3, np.nan))
            extra_sigma.append(cp.sigma if cp.role == "gcp" else np.full(3, np.nan))
            for ob in control.observations_of(name):
                iid = by_name.get(ob.image)
                if iid is None:
                    continue
                o_pose.append(pose_index[iid])
                o_point.append(j)
                o_uv.append(ob.uv)
                o_img.append(iid)
        if extra_X:
            X = np.vstack([X, extra_X])
            point_prior = np.vstack([point_prior, extra_prior])
            point_sigma = np.vstack([point_sigma, extra_sigma])
            point_rows = np.r_[point_rows, np.full(len(extra_X), -1)]
            obs_pose = np.r_[obs_pose, np.array(o_pose, np.int32)]
            obs_point = np.r_[obs_point, np.array(o_point, np.int32)]
            obs_uv = np.vstack([obs_uv, np.array(o_uv, float)])
            obs_sigma = np.r_[obs_sigma, np.full(len(o_pose), s.gcp_sigma_px)]
            obs_img = np.r_[obs_img, np.array(o_img, np.int64)]
            obs_key = np.r_[obs_key, np.full(len(o_pose), -1)]

    # camera position priors in the stored frame
    center_prior = np.full((len(ids), 3), np.nan)
    center_sigma = np.full((len(ids), 3), np.nan)
    if recon.frame.is_georeferenced:
        pr = [(k, recon.images[i].prior) for k, i in enumerate(ids) if recon.images[i].prior is not None]
        if pr:
            llh = np.array([(p.lat, p.lon, p.h) for _, p in pr])
            xyz = crsmod.transform(llh, "EPSG:4979", recon.frame.crs) - np.asarray(recon.frame.offset)
            for (k, p), c in zip(pr, xyz):
                if position_inliers is not None and not position_inliers.get(recon.images[ids[k]].name, True):
                    continue
                center_prior[k] = c
                center_sigma[k] = p.sigma

    report_prior, report_sigma = center_prior.copy(), center_sigma.copy()
    times = np.array([np.nan if recon.images[i].timestamp is None else recon.images[i].timestamp for i in ids])
    velocity = prior_velocities(times, report_prior)
    if not s.use_positions:  # reported against, not constrained
        center_prior = np.full_like(center_prior, np.nan)
        center_sigma = np.full_like(center_sigma, np.nan)
    rs = _rolling_shutter(recon, ids, cam_ids, pose_cam, R, times, velocity, obs_pose, obs_uv, s)

    intr_free = np.repeat(intrinsic_mask(s.refine_intrinsics)[None], len(cam_ids), axis=0)
    pose_free = np.ones((len(ids), 6), np.uint8)
    has_abs = np.isfinite(center_sigma).any() or len(gcp_names) > 0
    if not has_abs and len(ids) >= 2:
        # gauge: first pose fixed, scale fixed by the largest translation component of the second
        pose_free[0] = 0
        pose_free[1, 3 + int(np.argmax(np.abs(t[1] - t[0])))] = 0

    prob = BundleProblem(R, t, intr, pose_cam, X, obs_pose, obs_point, obs_uv, obs_sigma,
                         pose_free=pose_free, intr_free=intr_free, center_prior=center_prior,
                         center_sigma=center_sigma, point_prior=point_prior, point_sigma=point_sigma,
                         lever_arm=np.asarray(s.lever_arm, float), **rs.pop("problem"))
    layout = _Layout(ids, cam_ids, point_rows, obs_img, obs_key, gcp_names, gcp_first, report_prior, report_sigma,
                     velocity, rs.pop("readout"), rs, mtp_names)
    return prob, layout


MOTION_SIGMA = (0.03, 0.03, 0.03, 1.0, 1.0, 1.0)  # rad/s, m/s: prior on the motion during the readout


def _rolling_shutter(recon, ids, cam_ids, pose_cam, R, times, velocity, obs_pose, obs_uv, s: AdjustSettings) -> dict:
    """Readout time of each pose and the motion parameters of the rolling shutter model.

    The velocity prior is the flight velocity recorded with the photo (DJI
    XMP), else the one from the photo times and the GNSS positions, else from
    the camera centres of the model. A photo
    without a usable velocity is not corrected: in a nadir block the motion
    on its own is not separable from the focal length and the flying height.
    """
    N = len(ids)
    cams = []
    readout_cam = np.zeros(len(cam_ids))
    for k, cid in enumerate(cam_ids):
        first = next((recon.images[i] for i in ids if recon.images[i].camera_id == cid), None)
        meta = first.meta if first is not None else {}
        make, model = str(meta.get("make", "") or ""), str(meta.get("model", "") or "")
        if not model:
            make, model = "", recon.cameras[cid].label
        r = rolling_shutter.resolve(make, model, s.rolling_shutter, s.readout_ms)
        readout_cam[k] = r.seconds
        label = recon.cameras[cid].label or " ".join(x for x in (make, model) if x) or f"camera {cid}"
        cams.append({"camera": cid, "label": label, "readout_ms": round(r.ms, 3),
                     "reason": r.reason, "source": r.source})
    out: dict = {"cameras": cams, "enabled": False}
    readout = readout_cam[pose_cam] if N else np.zeros(0)
    problem: dict = {}
    if np.any(readout > 0):
        vel = np.full((N, 3), np.nan)
        source = np.full(N, "", object)
        if recon.frame.is_georeferenced:  # flight velocity recorded with the photo (DJI XMP), east/north/up
            for k, i in enumerate(ids):
                v = recon.images[i].meta.get("speed_enu")
                if v is not None and len(v) == 3 and np.all(np.isfinite(v)):
                    vel[k], source[k] = v, "photo"
        for name, cand in (("positions", velocity), ("model", None)):
            missing = ~np.isfinite(vel).all(axis=1)
            if not missing.any():
                break
            if cand is None:  # camera centres of the model where no position exists
                cand = prior_velocities(times, recon.centers(ids))
            cand = np.asarray(cand, float)
            fill = missing & np.isfinite(cand).all(axis=1)
            vel[fill], source[fill] = cand[fill], name
        usable = np.isfinite(vel).all(axis=1) & (readout > 0)
        out["images_without_speed"] = int(np.sum((readout > 0) & ~usable))
        readout = np.where(usable, readout, 0.0)
        if usable.any():
            motion = np.zeros((N, 6))
            motion[usable, 3:] = np.einsum("nij,nj->ni", R[usable], vel[usable])
            sig = np.array(MOTION_SIGMA, float)
            if not recon.frame.is_georeferenced:  # model units: scale the velocity sigma with the speed
                speed = float(np.median(np.linalg.norm(vel[usable], axis=1)))
                sig[3:] = max(0.1 * speed, 1e-9)
            heights = np.array([recon.cameras[cam_ids[c]].height for c in pose_cam], float)
            obs_time = np.zeros(len(obs_pose))
            on = readout[obs_pose] > 0
            obs_time[on] = rolling_shutter.row_time(obs_uv[on, 1], heights[obs_pose[on]], readout[obs_pose[on]])
            problem = dict(obs_time=obs_time, motion=motion, motion_free=np.repeat(usable[:, None], 6, axis=1),
                           motion_prior=motion.copy(), motion_sigma=np.tile(sig, (N, 1)))
            out.update(enabled=True, images=int(usable.sum()),
                       speed_m_s=float(np.median(np.linalg.norm(vel[usable], axis=1))),
                       speed_from={n: int(np.sum(source[usable] == n)) for n in ("photo", "positions", "model")
                                   if np.any(source[usable] == n)})
    out["problem"] = problem
    out["readout"] = readout
    return out


def _shutter_effect(p: BundleProblem, lay: _Layout) -> dict:
    """Image shift (px) of the tie points caused by the motion during the readout, per corrected photo.

    The poses hold the middle of the readout; dense matching uses them
    without the motion, so this is the in-image effect that remains there.
    """
    from topolux.ba._numpy import _project

    on = lay.readout[p.obs_pose] > 0
    if not on.any():
        return {}
    i = p.obs_pose[on]
    cam = p.pose_cam[i]
    M = int(on.sum())
    args = (p.R[i], p.t[i], p.intr[cam, :9], p.intr[cam, 9:12], p.X[p.obs_point[on]], np.zeros((M, 3)),
            np.zeros((M, 3)))
    a, _ = _project(*args)
    b, _ = _project(*args, p.motion[i], p.obs_time[on])
    d = np.linalg.norm(a - b, axis=1)
    per = np.full(len(p.R), np.nan)
    np.fmax.at(per, i, d)
    per = per[np.isfinite(per)]
    return {"median_px": float(np.median(per)), "max_px": float(np.max(per))} if len(per) else {}


def _log_far_marks(cur: BundleProblem, lay: _Layout, err: np.ndarray, control_obs: np.ndarray, limit: float,
                   rnd: int, recon: Reconstruction, obs_image: np.ndarray) -> None:
    """Name the control point marks whose error is above the outlier limit after a round (they stay in)."""
    names = lay.gcp_names + lay.mtp_names
    far = np.flatnonzero(control_obs & ~(err <= limit * cur.obs_sigma))
    if not len(far):
        return
    shown = ", ".join(f"{names[int(cur.obs_point[o]) - lay.gcp_first]} in {recon.images[int(obs_image[o])].name} "
                      f"{err[o]:.1f} px" for o in far[np.argsort(-err[far])][:8])
    log.info("round %d: %d control point marks are more than %.1f px off (kept; check them if this stays after "
             "the last round): %s", rnd, len(far), limit * float(np.median(cur.obs_sigma[far])), shown)


def _drop_observations(prob: BundleProblem, keep: np.ndarray) -> BundleProblem:
    return prob.select_observations(keep)


def adjust(recon: Reconstruction, control: ControlSet | None = None, settings: AdjustSettings | None = None,
           position_inliers: dict[str, bool] | None = None, native: bool | None = None) -> AdjustResult:
    s = settings or AdjustSettings()
    if s.use_positions == "auto":
        used, why = positions_auto(recon, control)
    else:
        used, why = bool(s.use_positions), "set in the project"
    log.info("camera positions %s: %s", "constrain the adjustment" if used else "are left out of the adjustment", why)
    s = replace(s, use_positions=used)
    rig_on = _rig_photos(recon, s)
    if rig_on and s.rolling_shutter is not False:
        log.info("rolling shutter correction is off for the camera rig: the cameras share one pose per frame")
        s = replace(s, rolling_shutter=False)
    prob, lay = build_problem(recon, control, s, position_inliers)
    N, C, P, M = prob.sizes
    if N < 2 or M == 0:
        raise ValueError("bundle adjustment needs at least two registered images with tie points")
    log.info("bundle adjustment: %d images, %d cameras, %d points, %d observations", N, C, P, M)
    offsets = None
    if s.estimate_lever_arm or s.estimate_time_offset:
        offsets = _estimate_offsets(prob, lay, s, used, native)
    rig_m = None
    rig_report: dict = {"enabled": False}
    cur = prob
    if rig_on:
        cur, rig_m, rig_report = _to_rig(prob, lay, recon, s)
    rounds = []
    obs_keep = np.ones(M, bool)
    pos_off: list[int] = []
    result = None
    for rnd in range(max(1, s.rounds)):
        report_progress(rnd / max(1, s.rounds), f"adjustment round {rnd + 1}")
        result = solve(cur, s.options, native=native)
        sm = dict(result.summary)
        sm.pop("trace", None)
        rounds.append(sm)
        log.info("round %d: cost %.6g -> %.6g in %d iterations (%s, %s)", rnd + 1, sm["initial_cost"],
                 sm["final_cost"], sm["iterations"], sm["solver"], sm["termination"])
        if sm.get("linear_solves_at_limit"):
            log.info("round %d: the linear solver reached its step limit (%d) in %d of %d iterations", rnd + 1,
                     sm.get("pcg_limit", 0), sm["linear_solves_at_limit"], sm["iterations"])
        if rnd == max(1, s.rounds) - 1:
            break
        # outliers for the next round, starting from the adjusted state. Control point marks (GCPs and
        # manual tie points) are never dropped here: each one was placed by hand, and losing the marks of
        # a GCP takes it out of the datum. Marks far off are named in the log instead.
        err = result.errors
        control_obs = cur.obs_point >= lay.gcp_first
        bad_obs = ~(err <= s.outlier_px * cur.obs_sigma) & ~control_obs
        _log_far_marks(cur, lay, err, control_obs, s.outlier_px, rnd + 1, recon, lay.obs_image[obs_keep])
        new_prob = result.problem
        changed = False
        if bad_obs.any():
            idx = np.flatnonzero(obs_keep)
            obs_keep[idx[bad_obs]] = False
            new_prob = _drop_observations(new_prob, ~bad_obs)
            changed = True
        c = new_prob.antennas()
        z = np.abs(c - new_prob.center_prior) / new_prob.center_sigma
        bad_pos = np.nanmax(np.where(np.isfinite(z), z, 0.0), axis=1) > s.position_outlier_sigma
        if bad_pos.any():
            cp = new_prob.center_prior.copy()
            cs = new_prob.center_sigma.copy()
            cp[bad_pos] = np.nan
            cs[bad_pos] = np.nan
            pos_off.extend(int(k) for k in np.flatnonzero(bad_pos))
            new_prob.center_prior, new_prob.center_sigma = cp, cs
            changed = True
        if not changed:
            break
        cur = new_prob
    assert result is not None
    if rounds and rounds[-1].get("termination") == "max_iterations":
        log.warning("the last adjustment round stopped at the iteration limit (%d) before it converged; raise "
                    "adjust.max_iterations if the residuals below look wrong", s.options.max_iterations)
    out_p = result.problem
    rig_p = None
    if rig_m is not None:
        rig_p = out_p
        frames_off = set(pos_off)
        pos_off = [int(i) for i in np.flatnonzero(np.isin(rig_m.pose_of_image, list(frames_off)))]
        out_p = barig.expand(rig_p, rig_m, prob)
    out_recon, report = _write_back(recon, control, prob, out_p, lay, obs_keep, result.errors, pos_off, rounds)
    report["positions"] = {"used": used, "reason": why, "lever_arm": [float(v) for v in out_p.lever_arm[0]]
                           if len(out_p.lever_arm) else list(s.lever_arm)}
    if offsets is not None:
        report["offsets"] = offsets
    shutter = dict(lay.shutter)
    if shutter.get("enabled"):
        shutter["effect"] = _shutter_effect(out_p, lay)
        m = out_p.motion[lay.readout > 0]
        shutter["speed_fitted_m_s"] = float(np.median(np.linalg.norm(m[:, 3:], axis=1)))
        shutter["rotation_deg_s"] = float(np.degrees(np.median(np.linalg.norm(m[:, :3], axis=1))))
    report["rolling_shutter"] = shutter
    if s.precision:
        report_progress(0.95, "parameter precision")
        if rig_m is not None:
            _add_precision(report, rig_p, lay, recon, s, native, rig_m.image_of_pose)
        else:
            _add_precision(report, out_p, lay, recon, s, native)
    if rig_m is not None:
        sigmas = report.get("precision", {}).pop("sensors", None)
        rig_report["sensors"] = barig.sensor_report(rig_p, rig_m, sigmas)
    if rig_on or rig_report.get("reason"):
        report["rig"] = rig_report
    return AdjustResult(out_recon, report)


def _rig_photos(recon: Reconstruction, s: AdjustSettings) -> bool:
    """Whether the registered photos carry a camera rig from the import and the project uses it."""
    cfg = s.rig
    if cfg is None or getattr(cfg, "mode", "auto") == "off":
        return False
    n = sum(1 for i in recon.registered_ids if recon.images[i].meta.get("rig_frame") is not None)
    return n >= 2


def _rig_reference(prob: BundleProblem, sensor_of: dict[int, str], cfg) -> str:
    """The set reference camera, else the one looking most straight down, else the preset's."""
    names = sorted(set(sensor_of.values()))
    if cfg.reference and cfg.reference in names:
        return cfg.reference
    if cfg.reference:
        log.warning("rig: reference camera %r has no photos; choosing one", cfg.reference)
    down = {n: [] for n in names}
    for k, n in sensor_of.items():
        down[n].append(-prob.R[k, 2, 2])  # z of the viewing direction, down positive
    score = {n: float(np.median(v)) for n, v in down.items() if v}
    if score and max(score.values()) > 0.5:
        return max(score, key=score.get)
    from topolux.core.rig import PRESETS

    pre = PRESETS.get(cfg.preset)
    if pre is not None and pre.reference in names:
        return pre.reference
    return names[0]


def _to_rig(prob: BundleProblem, lay: _Layout, recon: Reconstruction, s: AdjustSettings):
    """Rig form of the per-photo problem from the photos' rig camera and frame."""
    from topolux.core.rig import nominal

    cfg = s.rig
    sensor_of: dict[int, str] = {}
    frames_d: dict[int, dict[str, int]] = {}
    for k, iid in enumerate(lay.image_ids):
        meta = recon.images[iid].meta
        f, sn = meta.get("rig_frame"), meta.get("rig_sensor")
        if f is None or not sn:
            continue
        sensor_of[k] = sn
        frames_d.setdefault(int(f), {})
        if sn not in frames_d[int(f)]:
            frames_d[int(f)][sn] = k
    reference = _rig_reference(prob, sensor_of, cfg)
    names = sorted(set(sensor_of.values()))
    nom = nominal(cfg, names, reference)
    fixed = cfg.constants == "fixed"
    use_nom = fixed or cfg.rotation_sigma_deg is not None or cfg.offset_sigma_m is not None
    if fixed and set(nom) < set(names) - {reference}:
        log.warning("rig: constants 'fixed' needs rotation_deg for every camera; they are solved instead")
        fixed, use_nom = False, cfg.rotation_sigma_deg is not None or cfg.offset_sigma_m is not None
    frames = [frames_d[f] for f in sorted(frames_d)]
    rp, m = barig.to_frames(prob, frames, reference, cfg.rotation_sigma_deg if use_nom else None,
                            cfg.offset_sigma_m if use_nom else None, nom if use_nom else None, fixed)
    rep = {"enabled": True, "reference": reference, "frames": int(sum(reference in f for f in frames)),
           "photos_tied": m.n_rigged,
           "constants": "fixed" if fixed else ("solved with prior" if use_nom else "solved"),
           "preset": cfg.preset}
    rep["photos_own_pose"] = int(len(rp.R) - rep["frames"])
    return rp, m, rep


def _add_precision(report: dict, p: BundleProblem, lay: _Layout, recon: Reconstruction, s: AdjustSettings,
                   native, pose_image: np.ndarray | None = None) -> None:
    """Standard deviations of the intrinsics and camera poses (see :mod:`topolux.ba.covariance`)."""
    from topolux.ba.covariance import estimate, position_stats

    est = estimate(p, s.options, native)
    for row, cam in zip(report.get("intrinsics", []), est.get("intrinsics", [])):
        row["sigma"] = cam["sigma"]
        row["correlation"] = cam["correlation"]
        row["high_correlation"] = cam["high_correlation"]
    rows = est.pop("pose_rows", [])
    est.pop("intrinsics", None)
    est["positions"] = position_stats(rows)
    img = (lambda i: lay.image_ids[int(pose_image[i])]) if pose_image is not None else (  # noqa: E731
        lambda i: lay.image_ids[i])
    est["cameras"] = [{"image": recon.images[img(i)].name, "sx": r[0], "sy": r[1], "sz": r[2],
                       "omega_deg": r[3], "phi_deg": r[4], "kappa_deg": r[5]} for i, *r in rows]
    report["precision"] = est
    log.info("parameter precision: sigma0 %.3f, %d poses evaluated in %.2f s", est.get("sigma0", float("nan")),
             est.get("poses_evaluated", 0), est.get("seconds", 0.0))


OFFSET_ROUNDS = 4
NADIR_DEG = 15.0  # median camera tilt below which a block counts as nadir
MAX_LEVER_SIGMA = 0.2  # m; a less certain lever arm estimate is not applied
MAX_TIME_SIGMA = 0.2  # s


def _estimate_offsets(prob: BundleProblem, lay: _Layout, s: AdjustSettings, used: bool, native) -> dict:
    """Solve the lever arm and the timing offset; corrects ``prob`` and ``lay`` in place.

    The cameras are oriented by the GCPs alone when three or more are
    measured, otherwise by the tie points under positions weighted ten times
    looser, so the positions' systematic errors stay visible in the
    differences that the offsets are fitted to.
    """
    notes = []
    n_gcp = len(lay.gcp_names)
    lever = s.estimate_lever_arm
    if lever and n_gcp < 3:
        lever = False
        notes.append("the lever arm needs three or more measured GCPs")
    timing = s.estimate_time_offset
    n_vel = int(np.isfinite(lay.velocity).all(axis=1).sum()) if lay.velocity is not None else 0
    if timing and n_vel < 6:
        timing = False
        notes.append("the timing offset needs photo times and positions of at least six photos")
    if not used and n_gcp < 3:
        lever = timing = False
        notes.append("the positions are not used in the adjustment and fewer than three GCPs are measured")
    axes = [lever] * 3
    if lever:
        view = prob.R[:, 2, :]  # viewing direction of each camera in the frame
        tilt = np.degrees(np.arccos(np.clip(-view[:, 2], -1.0, 1.0)))
        refined = {n for n, f in zip(INTRINSIC_NAMES, intrinsic_mask(s.refine_intrinsics)) if f}
        if np.median(tilt) < NADIR_DEG:
            # over nadir photos a shift of the camera across the view moves the image like the principal
            # point does, and a shift along it like the focal length does
            if refined & {"cx", "cy"}:
                axes[0] = axes[1] = False
            if refined & {"fx", "fy"}:
                axes[2] = False
            if not all(axes):
                notes.append("in a nadir block the lever arm moves the photos like the refined camera "
                             "calibration does; the set value is kept for axis " +
                             ", ".join("xyz"[a] for a in range(3) if not axes[a]) + ", so measure it")
            if not any(axes):
                lever = False
    out: dict = {"lever_arm_estimated": lever, "time_offset_estimated": timing, "notes": notes}
    if not (lever or timing):
        return out
    has = np.isfinite(lay.center_sigma).all(axis=1)
    L = np.array(prob.lever_arm[0], float)
    dt_total = 0.0
    good = None
    correlated: set[int] = set()
    for rnd in range(OFFSET_ROUNDS):
        probe = prob.copy()
        if n_gcp >= 3:
            probe.center_prior = np.full_like(prob.center_prior, np.nan)
            probe.center_sigma = np.full_like(prob.center_sigma, np.nan)
        else:
            probe.center_prior = lay.center_prior.copy()
            probe.center_sigma = lay.center_sigma * 10.0
        report_progress(0.0, f"lever arm and timing, round {rnd + 1}")
        res = solve(probe, s.options, native=native)
        p = res.problem
        fit = fit_offsets(p.R, p.antennas(), lay.center_prior, lay.center_sigma, lay.velocity, axes, timing)
        if fit is None:
            if good is None:
                notes.append("the offsets could not be determined from this block")
            break
        bad = (lever and np.nanmax(fit.lever_sigma, initial=0.0) > MAX_LEVER_SIGMA) or (
            timing and fit.time_sigma > MAX_TIME_SIGMA)
        if bad:
            if good is None:
                notes.append("the offsets are too uncertain in this block and were not applied")
            break
        good = fit
        correlated |= set(fit.correlated)
        axes = list(fit.lever_axes)  # axes tied to the timing offset stay fixed from now on
        L = L + fit.d_lever
        shift = lay.velocity * fit.d_time
        lay.center_prior[has] += np.nan_to_num(shift[has])
        sel = np.isfinite(prob.center_sigma).all(axis=1)
        prob.center_prior[sel] += np.nan_to_num(shift[sel])
        dt_total += fit.d_time
        prob.lever_arm = np.ascontiguousarray(np.broadcast_to(L, prob.lever_arm.shape))
        # warm start from the probe
        prob.R, prob.t, prob.X, prob.intr = p.R.copy(), p.t.copy(), p.X.copy(), p.intr.copy()
        log.info("offsets round %d: lever arm %s m, timing %+.4f s (%d images, RMS %.3f m)", rnd + 1,
                 np.round(L, 4).tolist(), s.time_offset_s + dt_total, fit.images, fit.rms)
        if np.max(np.abs(fit.d_lever)) < 1e-3 and abs(fit.d_time) < 1e-3:
            break
    if good is not None:
        if lever:
            out["lever_arm"] = [float(v) for v in L]
            out["lever_arm_sigma"] = [None if not np.isfinite(v) else float(v) for v in good.lever_sigma]
            out["lever_arm_axes"] = ["xyz"[a] for a in range(3) if axes[a]]
            out["lever_arm_estimated"] = any(axes)
        if correlated:
            notes.append("lever arm axis " + ", ".join("xyz"[a] for a in sorted(correlated)) + " moves like the "
                         "timing offset along the flight lines; it stays at the set value")
        if timing:
            out["time_offset_s"] = float(s.time_offset_s + dt_total)
            out["time_offset_sigma_s"] = float(good.time_sigma)
        out["images"] = good.images
        out["rms_m"] = good.rms
    else:
        out["lever_arm_estimated"] = out["time_offset_estimated"] = False
    return out


def _write_back(recon, control, prob0, p, lay: _Layout, obs_keep, errors, pos_off, rounds):
    poses = dict(recon.poses)
    readout = lay.readout if lay.readout is not None else np.zeros(len(lay.image_ids))
    for k, iid in enumerate(lay.image_ids):
        rolling = readout[k] > 0
        poses[iid] = Pose(p.R[k], p.t[k], p.motion[k] if rolling else None, readout[k] if rolling else 0.0)
    cameras = dict(recon.cameras)
    intr_report = []
    for k, cid in enumerate(lay.cam_ids):
        before = recon.cameras[cid].brown
        cam = _upgrade_model(recon.cameras[cid], p.intr[k])
        cameras[cid] = cam
        intr_report.append({"camera": cid, "label": recon.cameras[cid].label, "model": cam.model,
                            "before": dict(zip(INTRINSIC_NAMES, map(float, before[:9]))),
                            "after": dict(zip(INTRINSIC_NAMES, map(float, p.intr[k, :9])))})
    points = recon.points.copy()
    errs = recon.errors.astype(float).copy()
    tie = lay.point_rows >= 0
    rows = lay.point_rows[tie]
    points[rows] = p.X[: len(rows)]
    # per-point mean reprojection error of the kept observations
    kept_point = prob0.obs_point[obs_keep]
    tie_obs = kept_point < lay.gcp_first
    e = np.where(np.isfinite(errors), errors, 0.0)
    sums = np.bincount(kept_point[tie_obs], weights=e[tie_obs], minlength=len(p.X))
    cnts = np.bincount(kept_point[tie_obs], minlength=len(p.X))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_err = sums / cnts
    errs[rows] = np.where(cnts[: len(rows)] > 0, mean_err[: len(rows)], errs[rows])
    # drop outlier observations from the tracks
    observations = {i: Observations(o.xy, o.point_ids.copy()) for i, o in recon.observations.items()}
    dropped = ~obs_keep & (lay.obs_key >= 0)
    for iid, key in zip(lay.obs_image[dropped], lay.obs_key[dropped]):
        observations[int(iid)].point_ids[int(key)] = -1
    out = Reconstruction(cameras, recon.images, poses, recon.point_ids.copy(), points, recon.colors.copy(),
                         errs, observations, recon.frame)

    rep: dict = {"method": "bundle_adjustment", "rounds": rounds, "intrinsics": intr_report,
                 "target_crs": recon.frame.crs, "offset": list(recon.frame.offset)}
    tie_err = errors[(prob0.obs_point[obs_keep] < lay.gcp_first)]
    rep["reprojection_px"] = summary(tie_err)
    rep["observations"] = {"total": int(len(obs_keep)), "dropped": int((~obs_keep).sum())}
    # camera positions (antenna positions where a lever arm is set)
    c = p.antennas()
    rows_cam = []
    has = np.isfinite(lay.center_sigma).any(axis=1)
    off_set = set(pos_off)
    for k in np.flatnonzero(has):
        d = c[k] - lay.center_prior[k]
        rows_cam.append({"image": recon.images[lay.image_ids[k]].name, "dx": float(d[0]), "dy": float(d[1]),
                         "dz": float(d[2]), "inlier": k not in off_set})
    if rows_cam:
        res = np.array([[r["dx"], r["dy"], r["dz"]] for r in rows_cam if r["inlier"]])
        rep["camera_positions"] = residual_stats(res)
        rep["camera_residuals"] = rows_cam
        rep["position_outliers"] = [r["image"] for r in rows_cam if not r["inlier"]]
    if lay.mtp_names:
        first = lay.gcp_first + len(lay.gcp_names)
        mtp_rows = []
        for n_, name in enumerate(lay.mtp_names):
            j = first + n_
            sel = (prob0.obs_point == j) & obs_keep
            ej = errors[np.flatnonzero(sel[obs_keep])] if sel.any() else np.zeros(0)
            mtp_rows.append({"name": name, "views": int(sel.sum()),
                             "reproj_px": float(np.nanmean(ej)) if len(ej) else None,
                             "max_px": float(np.nanmax(ej)) if len(ej) else None,
                             **dict(zip("xyz", map(float, p.X[j] + np.asarray(recon.frame.offset))))})
        rep["mtp_residuals"] = mtp_rows
    # control: GCPs from the adjusted points, check points triangulated with the adjusted poses
    if control is not None and control.points and recon.frame.is_georeferenced:
        ctrl = _control_in_frame(control, recon.frame)
        off = np.asarray(recon.frame.offset)
        rays = triangulate_control(out, control)
        gcp_rows, gcp_unused = [], []
        for n_, name in enumerate(lay.gcp_names):
            j = lay.gcp_first + n_
            sel = (prob0.obs_point == j) & obs_keep
            ej = errors[np.flatnonzero(sel[obs_keep])] if sel.any() else np.zeros(0)
            used = int(sel.sum()) >= 2
            if used:
                d = p.X[j] - ctrl[name]
                views, rep_px = int(sel.sum()), float(np.nanmean(ej)) if len(ej) else None
            elif name in rays:
                # not held by the adjustment: its own marks against the adjusted photos, like a check point
                d = rays[name][0] - ctrl[name]
                views, rep_px = int(rays[name][2]), float(np.mean(rays[name][1]))
            else:
                gcp_unused.append(name)
                continue
            gcp_rows.append({"name": name, "dx": float(d[0]), "dy": float(d[1]), "dz": float(d[2]),
                             "views": views, "reproj_px": rep_px, "used": used,
                             **dict(zip("xyz", map(float, ctrl[name] + off)))})
        rep["gcp_residuals"] = gcp_rows
        # only the GCPs the adjustment held count: a point without marks sits on its coordinates (zero residual)
        rep["gcp_stats"] = residual_stats(np.array([[r["dx"], r["dy"], r["dz"]] for r in gcp_rows if r["used"]]))
        not_used = [r["name"] for r in gcp_rows if not r["used"]] + gcp_unused
        if not_used:
            rep["gcp_not_used"] = not_used
            log.warning("GCPs without marks in the adjustment: %s; their residuals are not in the GCP RMSE",
                        ", ".join(not_used))
        free = [n for n in lay.gcp_names if n in rays]
        if len(free) >= 4:
            # the adjustment pulls every GCP onto its coordinates; the marks alone show which one disagrees
            rep["gcp_check"] = check_control(free, np.array([rays[n][0] for n in free]),
                                             np.array([ctrl[n] for n in free]),
                                             np.array([control.points[n].sigma for n in free]))
            log_control_check(rep["gcp_check"])
        cp_rows = []
        for name, (Xc, ec, nv) in rays.items():
            if control.points[name].role != "cp":
                continue
            d = Xc - ctrl[name]
            cp_rows.append({"name": name, "dx": float(d[0]), "dy": float(d[1]), "dz": float(d[2]),
                            "views": int(nv), "reproj_px": float(np.mean(ec)),
                            **dict(zip("xyz", map(float, ctrl[name] + off)))})
        rep["cp_residuals"] = cp_rows
        rep["cp_stats"] = residual_stats(np.array([[r["dx"], r["dy"], r["dz"]] for r in cp_rows]))
        rep["control_not_triangulated"] = sorted(set(control.points) - set(lay.gcp_names) - set(lay.mtp_names)
                                                 - {r["name"] for r in cp_rows})
    return out, rep


__all__ = ["AdjustResult", "AdjustSettings", "adjust", "build_problem", "intrinsic_mask"]

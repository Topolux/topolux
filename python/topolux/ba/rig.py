"""Camera rigs in the bundle adjustment.

A rig is a set of cameras fixed to each other that take their photos at the
same moment (a frame), such as a five-camera oblique head. In the
adjustment each frame has one pose, that of its reference camera, and every
other camera (sensor) of the rig has a rotation and offset relative to it
that is the same in all frames and solved as an unknown:

    x_sensor = R_s (R_frame X + t_frame) + t_s

:func:`to_frames` turns a problem with one pose per photo into this form,
:func:`expand` turns the result back into one pose per photo.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

import numpy as np

from topolux.ba.problem import BundleProblem

log = logging.getLogger(__name__)


@dataclass
class RigMap:
    """How the photos of a per-photo problem map to frames and sensors."""

    pose_of_image: np.ndarray    # (N_img,) frame pose of each photo
    sensor_of_image: np.ndarray  # (N_img,) rig sensor of each photo, -1 = the frame's reference camera
    image_of_pose: np.ndarray    # (N_pose,) photo whose pose each frame pose is
    sensor_names: list[str] = field(default_factory=list)
    reference: str = ""
    spread: list[dict] = field(default_factory=list)  # scatter of the per-photo relative poses before the rig

    @property
    def n_rigged(self) -> int:
        return int(np.sum(self.sensor_of_image >= 0))


def mean_rotation(Rs: np.ndarray) -> np.ndarray:
    """Chordal mean of rotations (n, 3, 3)."""
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def _angle_deg(R: np.ndarray) -> np.ndarray:
    c = np.clip(0.5 * (np.trace(R, axis1=-2, axis2=-1) - 1.0), -1.0, 1.0)
    return np.degrees(np.arccos(c))


def to_frames(prob: BundleProblem, frames: list[dict[str, int]], reference: str,
              rotation_sigma_deg: float | None = None, offset_sigma_m: float | None = None,
              nominal: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
              fixed: bool = False) -> tuple[BundleProblem, RigMap]:
    """Rig form of a per-photo problem.

    ``frames`` lists per frame the problem pose index of each sensor's photo
    (``{sensor name: pose index}``), ``reference`` names the sensor whose
    pose the frame takes. Frames without their reference photo keep one pose
    per photo. The sensor constants start from the average relative pose
    over the frames, or from ``nominal`` ({name: (R_s, t_s)}) where given;
    with sigmas the nominal values (else the averages) act as a prior.
    ``fixed`` holds the constants at their start values.
    """
    N = len(prob.R)
    names = sorted({s for f in frames for s in f if s != reference})
    sidx = {s: k for k, s in enumerate(names)}
    pose_of_image = np.arange(N)
    sensor_of_image = np.full(N, -1)
    rel: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {s: [] for s in names}
    cam_votes: dict[str, list[int]] = {s: [] for s in names}
    for f in frames:
        ref = f.get(reference)
        if ref is None:
            continue
        for s, k in f.items():
            if s == reference or k == ref:
                continue
            pose_of_image[k] = ref
            sensor_of_image[k] = sidx[s]
            Rs = prob.R[k] @ prob.R[ref].T
            rel[s].append((Rs, prob.t[k] - Rs @ prob.t[ref]))
            cam_votes[s].append(int(prob.pose_cam[k]))
    S = len(names)
    sensor_R = np.tile(np.eye(3), (S, 1, 1))
    sensor_t = np.zeros((S, 3))
    sensor_cam = np.zeros(S, np.int32)
    spread = []
    for s, k in sidx.items():
        pairs = rel[s]
        if pairs:
            Ra = np.array([p[0] for p in pairs])
            ta = np.array([p[1] for p in pairs])
            sensor_R[k] = mean_rotation(Ra)
            sensor_t[k] = np.median(ta, axis=0)
            dev = _angle_deg(np.einsum("nij,kj->nik", Ra, sensor_R[k]))
            spread.append({"sensor": s, "frames": len(pairs), "rotation_rms_deg": float(np.sqrt(np.mean(dev**2))),
                           "offset_rms": float(np.sqrt(np.mean(np.sum((ta - sensor_t[k]) ** 2, axis=1))))})
            sensor_cam[k] = np.bincount(cam_votes[s]).argmax()
        if nominal and s in nominal:
            sensor_R[k], sensor_t[k] = np.asarray(nominal[s][0], float), np.asarray(nominal[s][1], float)
    # photos whose camera differs from their sensor's stay on their own
    for k in np.flatnonzero(sensor_of_image >= 0):
        if prob.pose_cam[k] != sensor_cam[sensor_of_image[k]]:
            pose_of_image[k], sensor_of_image[k] = k, -1
    keep = np.flatnonzero(sensor_of_image < 0)  # photos that keep their own pose
    new_index = np.full(N, -1)
    new_index[keep] = np.arange(len(keep))
    pose_of_image = new_index[pose_of_image]
    sigma = np.full((S, 6), np.nan)
    if rotation_sigma_deg is not None and rotation_sigma_deg > 0:
        sigma[:, :3] = np.radians(rotation_sigma_deg)
    if offset_sigma_m is not None and offset_sigma_m > 0:
        sigma[:, 3:] = offset_sigma_m
    used = np.isin(np.arange(S), sensor_of_image[sensor_of_image >= 0])
    free = np.repeat((used & (not fixed))[:, None], 6, axis=1).astype(np.uint8)
    p = replace(prob, R=prob.R[keep], t=prob.t[keep], pose_cam=prob.pose_cam[keep],
                pose_free=prob.pose_free[keep], center_prior=prob.center_prior[keep],
                center_sigma=prob.center_sigma[keep], lever_arm=prob.lever_arm[keep],
                motion=np.zeros((len(keep), 6)), motion_free=np.zeros((len(keep), 6), np.uint8),
                motion_prior=None, motion_sigma=None, obs_time=None,
                obs_pose=pose_of_image[prob.obs_pose].astype(np.int32),
                obs_sensor=sensor_of_image[prob.obs_pose].astype(np.int32),
                sensor_R=sensor_R, sensor_t=sensor_t, sensor_cam=sensor_cam, sensor_free=free,
                sensor_prior_R=sensor_R.copy(), sensor_prior_t=sensor_t.copy(), sensor_sigma=sigma)
    _fix_gauge(p, prob)
    m = RigMap(pose_of_image, sensor_of_image, keep, names, reference, spread)
    log.info("camera rig: %d frames, %d sensors besides %s, %d photos tied to their frame",
             int(np.sum([reference in f for f in frames])), S, reference or "the reference", m.n_rigged)
    return p, m


def _fix_gauge(p: BundleProblem, prob: BundleProblem) -> None:
    """Without positions or control the first pose and one coordinate of the second stay fixed."""
    if not np.any(~prob.pose_free.astype(bool)):
        return
    has_abs = np.isfinite(p.center_sigma).any() or np.isfinite(p.point_sigma).any()
    if has_abs or len(p.R) < 2:
        return
    p.pose_free[:] = 1
    p.pose_free[0] = 0
    p.pose_free[1, 3 + int(np.argmax(np.abs(p.t[1] - p.t[0])))] = 0


def expand(p: BundleProblem, m: RigMap, template: BundleProblem) -> BundleProblem:
    """Per-photo problem with the adjusted rig: one pose per photo, observations as in ``template``.

    The lever arm of a sensor photo is moved so that it still points at the
    frame's antenna (L_s = R_s L + t_s).
    """
    R, t = p.image_poses(m.pose_of_image, m.sensor_of_image)
    lever = p.lever_arm[m.pose_of_image].copy()
    rig = m.sensor_of_image >= 0
    if rig.any():
        s = m.sensor_of_image[rig]
        lever[rig] = np.einsum("nij,nj->ni", p.sensor_R[s], lever[rig]) + p.sensor_t[s]
    cp, cs = template.center_prior.copy(), template.center_sigma.copy()
    cp[m.image_of_pose], cs[m.image_of_pose] = p.center_prior, p.center_sigma
    return replace(template, R=R, t=t, intr=p.intr, X=p.X, lever_arm=lever, center_prior=cp, center_sigma=cs,
                   obs_pose=image_obs_pose(p, m),
                   obs_point=p.obs_point, obs_uv=p.obs_uv, obs_sigma=p.obs_sigma,
                   obs_time=np.zeros(len(p.obs_pose)), obs_sensor=None, sensor_R=None, sensor_t=None,
                   sensor_cam=None, sensor_free=None, sensor_prior_R=None, sensor_prior_t=None, sensor_sigma=None,
                   motion=np.zeros((len(R), 6)), motion_free=np.zeros((len(R), 6), np.uint8),
                   motion_prior=None, motion_sigma=None)


def image_obs_pose(p: BundleProblem, m: RigMap) -> np.ndarray:
    """Photo index of each observation of a rig problem."""
    S1 = len(m.sensor_names) + 1
    lut = np.full(len(m.image_of_pose) * S1, -1, np.int64)
    lut[m.pose_of_image * S1 + m.sensor_of_image + 1] = np.arange(len(m.pose_of_image))
    return lut[p.obs_pose.astype(np.int64) * S1 + p.obs_sensor + 1].astype(np.int32)


def sensor_report(p: BundleProblem, m: RigMap, precision: list[dict] | None = None) -> list[dict]:
    """Adjusted constants of each sensor: angle to the reference camera, rotation angles and offset."""
    from topolux.core.rig import opk_from_matrix

    out = []
    spread = {d["sensor"]: d for d in m.spread}
    for k, name in enumerate(m.sensor_names):
        Rs, ts = p.sensor_R[k], p.sensor_t[k]
        offset = -Rs.T @ ts  # sensor centre in the reference camera frame
        row = {"sensor": name, "photos": int(np.sum(m.sensor_of_image == k)),
               "angle_deg": float(_angle_deg(Rs)), "rotation_deg": [float(v) for v in opk_from_matrix(Rs.T)],
               "offset_m": [float(v) for v in offset]}
        if name in spread:
            row["spread_before"] = spread[name]
        if precision and k < len(precision):
            row["sigma"] = precision[k]
        out.append(row)
    return out


__all__ = ["RigMap", "expand", "image_obs_pose", "mean_rotation", "sensor_report", "to_frames"]

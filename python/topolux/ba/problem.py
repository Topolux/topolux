"""Array form of a bundle adjustment problem and the solver dispatch."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

import numpy as np

log = logging.getLogger(__name__)

POSE_DIM = 6
MOTION_DIM = 6
SENSOR_DIM = 6
INTR_DIM = 9
INTRINSIC_NAMES = ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3")


@dataclass
class BundleProblem:
    """Parameters, structure and priors of one adjustment.

    Poses are world-to-camera (x = R X + t); intrinsics are 12-element Brown
    vectors of which the first nine can be refined. A NaN sigma switches a
    prior off for that axis. Flags are 1 for free parameters.
    """

    R: np.ndarray            # (N, 3, 3)
    t: np.ndarray            # (N, 3)
    intr: np.ndarray         # (C, 12)
    pose_cam: np.ndarray     # (N,) int32
    X: np.ndarray            # (P, 3)
    obs_pose: np.ndarray     # (M,) int32
    obs_point: np.ndarray    # (M,) int32
    obs_uv: np.ndarray       # (M, 2)
    obs_sigma: np.ndarray    # (M,)
    pose_free: np.ndarray | None = None    # (N, 6) uint8
    intr_free: np.ndarray | None = None    # (C, 9) uint8
    point_free: np.ndarray | None = None   # (P,) uint8
    center_prior: np.ndarray | None = None  # (N, 3)
    center_sigma: np.ndarray | None = None  # (N, 3)
    point_prior: np.ndarray | None = None   # (P, 3)
    point_sigma: np.ndarray | None = None   # (P, 3)
    # Offset of the GNSS antenna from the camera centre in the camera frame
    # (m). Centre priors then constrain the antenna A = C + R^T L.
    lever_arm: np.ndarray | None = None     # (N, 3)
    # Rolling shutter: time of each observation's image row relative to the
    # pose (s), and per pose the motion during the readout: angular velocity
    # (rad/s) and velocity (m/s), both in the camera frame. The camera
    # coordinates of an observation are x = (I + s [omega]x) (R X + t - s v).
    obs_time: np.ndarray | None = None      # (M,)
    motion: np.ndarray | None = None        # (N, 6)
    motion_free: np.ndarray | None = None   # (N, 6) uint8
    motion_prior: np.ndarray | None = None  # (N, 6)
    motion_sigma: np.ndarray | None = None  # (N, 6)
    # Camera rigs: a pose is then a rig frame (the pose of its reference
    # camera). An observation by another sensor s of the rig (obs_sensor >= 0)
    # sees x = R_s (R X + t) + t_s with the sensor constants shared by all
    # frames; free ones are solved, tied to sensor_prior_R/_t by sensor_sigma
    # (rotation rad, translation m; NaN = no prior). sensor_cam is the camera
    # (intrinsics) of each sensor.
    obs_sensor: np.ndarray | None = None      # (M,) int32, -1 = the pose's own camera
    sensor_R: np.ndarray | None = None        # (S, 3, 3)
    sensor_t: np.ndarray | None = None        # (S, 3)
    sensor_cam: np.ndarray | None = None      # (S,) int32
    sensor_free: np.ndarray | None = None     # (S, 6) uint8
    sensor_prior_R: np.ndarray | None = None  # (S, 3, 3)
    sensor_prior_t: np.ndarray | None = None  # (S, 3)
    sensor_sigma: np.ndarray | None = None    # (S, 6)

    def __post_init__(self):
        f64 = lambda a, shape: np.ascontiguousarray(np.asarray(a, dtype=np.float64).reshape(shape))  # noqa: E731
        self.R = f64(self.R, (-1, 3, 3))
        N = len(self.R)
        self.t = f64(self.t, (N, 3))
        self.intr = f64(self.intr, (-1, 12))
        C = len(self.intr)
        self.X = f64(self.X, (-1, 3))
        P = len(self.X)
        self.pose_cam = np.ascontiguousarray(self.pose_cam, dtype=np.int32).reshape(N)
        self.obs_pose = np.ascontiguousarray(self.obs_pose, dtype=np.int32).ravel()
        M = len(self.obs_pose)
        self.obs_point = np.ascontiguousarray(self.obs_point, dtype=np.int32).reshape(M)
        self.obs_uv = f64(self.obs_uv, (M, 2))
        self.obs_sigma = f64(np.broadcast_to(self.obs_sigma, (M,)), (M,))
        u8 = lambda a, shape, default: np.ascontiguousarray(  # noqa: E731
            np.full(shape, default, np.uint8) if a is None else np.asarray(a, dtype=np.uint8).reshape(shape))
        self.pose_free = u8(self.pose_free, (N, 6), 1)
        self.intr_free = u8(self.intr_free, (C, 9), 0)
        self.point_free = u8(self.point_free, (P,), 1)
        nan = lambda a, shape: f64(np.full(shape, np.nan) if a is None else a, shape)  # noqa: E731
        self.center_prior = nan(self.center_prior, (N, 3))
        self.center_sigma = nan(self.center_sigma, (N, 3))
        self.point_prior = nan(self.point_prior, (P, 3))
        self.point_sigma = nan(self.point_sigma, (P, 3))
        self.lever_arm = f64(np.zeros((N, 3)) if self.lever_arm is None else np.broadcast_to(self.lever_arm, (N, 3)),
                             (N, 3))
        self.obs_time = f64(np.zeros(M) if self.obs_time is None else np.broadcast_to(self.obs_time, (M,)).copy(), (M,))
        self.motion = f64(np.zeros((N, 6)) if self.motion is None else self.motion, (N, 6))
        self.motion_free = u8(self.motion_free, (N, 6), 0)
        self.motion_prior = nan(self.motion_prior, (N, 6))
        self.motion_sigma = nan(self.motion_sigma, (N, 6))
        self.sensor_R = f64(np.zeros((0, 3, 3)) if self.sensor_R is None else self.sensor_R, (-1, 3, 3))
        S = len(self.sensor_R)
        self.sensor_t = f64(np.zeros((S, 3)) if self.sensor_t is None else self.sensor_t, (S, 3))
        self.sensor_cam = np.ascontiguousarray(np.zeros(S) if self.sensor_cam is None else self.sensor_cam,
                                               dtype=np.int32).reshape(S)
        self.sensor_free = u8(self.sensor_free, (S, 6), 1)
        self.sensor_prior_R = f64(self.sensor_R.copy() if self.sensor_prior_R is None else self.sensor_prior_R,
                                  (S, 3, 3))
        self.sensor_prior_t = f64(self.sensor_t.copy() if self.sensor_prior_t is None else self.sensor_prior_t, (S, 3))
        self.sensor_sigma = nan(self.sensor_sigma, (S, 6))
        self.obs_sensor = np.ascontiguousarray(np.full(M, -1) if self.obs_sensor is None else self.obs_sensor,
                                               dtype=np.int32).reshape(M)
        if S == 0 and np.any(self.obs_sensor >= 0):
            raise ValueError("observations refer to rig sensors but none are defined")

    @property
    def pose_dim(self) -> int:
        """Parameters per pose in the reduced system: 6, or 12 when motion is estimated."""
        return POSE_DIM + MOTION_DIM if self.motion_free.any() else POSE_DIM

    @property
    def sensor_dim(self) -> int:
        """Parameters per rig sensor in the reduced system: 6 when any sensor is solved, else 0."""
        return SENSOR_DIM if len(self.sensor_R) and self.sensor_free.any() else 0

    @property
    def n_sensor_blocks(self) -> int:
        return len(self.sensor_R) if self.sensor_dim else 0

    def obs_cam(self) -> np.ndarray:
        """Camera (intrinsics) of each observation."""
        cam = self.pose_cam[self.obs_pose]
        if len(self.sensor_R):
            s = self.obs_sensor
            cam = np.where(s >= 0, self.sensor_cam[np.maximum(s, 0)], cam)
        return cam

    def sensor_offset(self) -> int:
        """First index of the sensor parameters in the reduced vector."""
        return self.pose_dim * len(self.R) + INTR_DIM * len(self.intr)

    def rig_args(self):
        """Rig arrays for the compiled solver, or None."""
        if not len(self.sensor_R):
            return None
        return (self.obs_sensor, self.sensor_R, self.sensor_t, self.sensor_cam, self.sensor_free,
                self.sensor_prior_R, self.sensor_prior_t, self.sensor_sigma)

    def image_poses(self, pose: np.ndarray, sensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World-to-camera rotation and translation of images given by frame and sensor (-1 = reference)."""
        R, t = self.R[pose], self.t[pose]
        sensor = np.asarray(sensor)
        rig = sensor >= 0
        if rig.any():
            s = sensor[rig]
            Rs, ts = self.sensor_R[s], self.sensor_t[s]
            t = t.copy()
            R = R.copy()
            t[rig] = np.einsum("nij,nj->ni", Rs, t[rig]) + ts
            R[rig] = Rs @ R[rig]
        return R, t

    def select_observations(self, keep: np.ndarray) -> "BundleProblem":
        """Copy without the observations where ``keep`` is false."""
        return replace(self, obs_pose=self.obs_pose[keep], obs_point=self.obs_point[keep],
                       obs_uv=self.obs_uv[keep], obs_sigma=self.obs_sigma[keep], obs_time=self.obs_time[keep],
                       obs_sensor=self.obs_sensor[keep])

    @property
    def sizes(self) -> tuple[int, int, int, int]:
        return len(self.R), len(self.intr), len(self.X), len(self.obs_pose)

    def copy(self) -> "BundleProblem":
        from dataclasses import fields

        return replace(self, **{f.name: getattr(self, f.name).copy() for f in fields(self)})

    def centers(self) -> np.ndarray:
        return -np.einsum("nji,nj->ni", self.R, self.t)

    def antennas(self) -> np.ndarray:
        """Positions the centre priors refer to: the camera centres moved by the lever arm."""
        return -np.einsum("nji,nj->ni", self.R, self.t - self.lever_arm)


@dataclass
class BundleOptions:
    max_iterations: int = 50
    huber: float = 2.0  # robust loss threshold in units of the observation sigma; 0 = least squares
    function_tolerance: float = 1e-7
    parameter_tolerance: float = 1e-9
    dense_max_dim: int = 1500
    # conjugate gradient steps per linear solve; 0 = the size of the reduced system (500 to 10000)
    pcg_max_iterations: int = 0
    pcg_tolerance: float = 1e-6


@dataclass
class BundleResult:
    problem: BundleProblem
    summary: dict = field(default_factory=dict)
    errors: np.ndarray = field(default_factory=lambda: np.zeros(0))  # reprojection error per observation (px)


def solve(problem: BundleProblem, options: BundleOptions | None = None, native: bool | None = None) -> BundleResult:
    """Run the adjustment on a copy of ``problem``.

    ``native`` picks the compiled solver (default: whatever
    :mod:`topolux.accel` uses). The NumPy solver is meant for small problems.
    """
    from topolux import accel

    options = options or BundleOptions()
    use_native = accel.using_native() if native is None else (native and accel.native_available())
    p = problem.copy()
    if use_native:
        from topolux import _core  # type: ignore[attr-defined]

        s = _core.bundle_adjust(
            p.R, p.t, p.intr, p.pose_cam, p.pose_free, p.intr_free, p.X, p.point_free,
            p.obs_pose, p.obs_point, p.obs_uv, p.obs_sigma, p.center_prior, p.center_sigma, p.lever_arm,
            p.point_prior, p.point_sigma, p.obs_time, p.motion, p.motion_free, p.motion_prior, p.motion_sigma,
            options.max_iterations, options.huber, options.function_tolerance,
            options.parameter_tolerance, options.dense_max_dim, options.pcg_max_iterations, options.pcg_tolerance,
            rig=p.rig_args(),
        )
        errors = np.asarray(s.pop("reprojection_errors"))
        s["backend"] = "native"
        return BundleResult(p, dict(s), errors)
    from topolux.ba import _numpy

    s, errors = _numpy.bundle_adjust(p, options)
    s["backend"] = "numpy"
    return BundleResult(p, s, errors)

"""Typed data model shared by all pipeline stages.

Large numeric data is kept in NumPy arrays so that it moves between Python
and the compiled core without copies. Everything here can be saved to and
loaded from a directory (JSON for metadata, ``.npz`` for arrays), which is
how stages hand results to each other.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from topolux.core.camera import CAMERA_MODELS, to_brown

# --------------------------------------------------------------------------
# rotations


def qvec_to_rotmat(q) -> np.ndarray:
    """Hamilton quaternion (w, x, y, z) to a 3x3 rotation matrix."""
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def rotmat_to_qvec(R) -> np.ndarray:
    """3x3 rotation matrix to a unit quaternion (w, x, y, z) with w >= 0."""
    R = np.asarray(R, dtype=np.float64)
    K = np.array(
        [
            [R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
            [R[1, 0] + R[0, 1], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
            [R[2, 0] + R[0, 2], R[2, 1] + R[1, 2], R[2, 2] - R[0, 0] - R[1, 1], 0],
            [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], R[0, 0] + R[1, 1] + R[2, 2]],
        ]
    ) / 3.0
    vals, vecs = np.linalg.eigh(K)
    q = vecs[[3, 0, 1, 2], np.argmax(vals)]
    return -q if q[0] < 0 else q


# --------------------------------------------------------------------------
# cameras, images, poses


@dataclass
class Camera:
    """Intrinsic calibration shared by one or more images."""

    id: int
    model: str
    width: int
    height: int
    params: np.ndarray
    label: str = ""

    def __post_init__(self):
        if self.model not in CAMERA_MODELS:
            raise ValueError(f"unsupported camera model {self.model!r}")
        self.params = np.asarray(self.params, dtype=np.float64)

    @property
    def brown(self) -> np.ndarray:
        return to_brown(self.model, self.params)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "model": self.model,
            "width": self.width,
            "height": self.height,
            "params": self.params.tolist(),
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Camera":
        return cls(**d)


@dataclass
class Pose:
    """World-to-camera transformation: x_cam = R @ X + t.

    With a rolling shutter ``R``, ``t`` hold the pose at the middle of the
    sensor readout (``readout`` seconds from the first row to the last) and
    ``motion`` the angular velocity (rad/s) and velocity (m/s) in the camera
    frame during it; see :mod:`topolux.core.rolling_shutter`.
    """

    R: np.ndarray
    t: np.ndarray
    motion: np.ndarray | None = None
    readout: float = 0.0

    def __post_init__(self):
        self.R = np.asarray(self.R, dtype=np.float64).reshape(3, 3)
        self.t = np.asarray(self.t, dtype=np.float64).reshape(3)
        if self.motion is not None:
            self.motion = np.asarray(self.motion, dtype=np.float64).reshape(6)
        self.readout = float(self.readout)

    @property
    def rolling(self) -> bool:
        """Whether the pose carries a rolling shutter motion."""
        return self.motion is not None and self.readout > 0

    def to_dict(self) -> dict:
        d = {"R": self.R.ravel().tolist(), "t": self.t.tolist()}
        if self.rolling:
            d["motion"] = self.motion.tolist()
            d["readout"] = self.readout
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Pose":
        return cls(np.array(d["R"]).reshape(3, 3), d["t"], d.get("motion"), d.get("readout", 0.0))

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t

    @classmethod
    def from_qvec(cls, qvec, tvec) -> "Pose":
        return cls(qvec_to_rotmat(qvec), tvec)

    @property
    def qvec(self) -> np.ndarray:
        return rotmat_to_qvec(self.R)


@dataclass
class PositionPrior:
    """A measured camera position, geodetic, with 1-sigma in east/north/up (m)."""

    lat: float
    lon: float
    h: float
    sigma: tuple[float, float, float] = (5.0, 5.0, 10.0)
    source: str = "exif"


@dataclass
class ImageRecord:
    id: int
    name: str
    path: str
    camera_id: int
    width: int = 0
    height: int = 0
    timestamp: float | None = None
    prior: PositionPrior | None = None
    gimbal: tuple[float, float, float] | None = None  # yaw, pitch, roll (deg)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ImageRecord":
        d = dict(d)
        if d.get("prior") is not None:
            p = dict(d["prior"])
            p["sigma"] = tuple(p["sigma"])
            d["prior"] = PositionPrior(**p)
        if d.get("gimbal") is not None:
            d["gimbal"] = tuple(d["gimbal"])
        return cls(**d)


@dataclass
class ImageSet:
    """Images and initial camera groups produced by the import stage."""

    cameras: dict[int, Camera] = field(default_factory=dict)
    images: dict[int, ImageRecord] = field(default_factory=dict)
    root: str = ""

    def by_name(self) -> dict[str, ImageRecord]:
        return {im.name: im for im in self.images.values()}

    def save(self, path: Path) -> None:
        data = {
            "root": self.root,
            "cameras": [c.to_dict() for c in self.cameras.values()],
            "images": [im.to_dict() for im in self.images.values()],
        }
        Path(path).write_text(json.dumps(data, indent=1))

    @classmethod
    def load(cls, path: Path) -> "ImageSet":
        data = json.loads(Path(path).read_text())
        cams = {c["id"]: Camera.from_dict(c) for c in data["cameras"]}
        ims = {d["id"]: ImageRecord.from_dict(d) for d in data["images"]}
        return cls(cams, ims, data.get("root", ""))


# --------------------------------------------------------------------------
# coordinate frame


@dataclass
class Frame:
    """Coordinate frame of stored coordinates.

    ``crs`` is None for an arbitrary SfM frame. Stored coordinates are
    ``true - offset``; the offset keeps float precision for large projected
    coordinates.
    """

    crs: str | None = None
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def is_georeferenced(self) -> bool:
        return self.crs is not None

    def to_dict(self) -> dict:
        return {"crs": self.crs, "offset": list(self.offset)}

    @classmethod
    def from_dict(cls, d: dict) -> "Frame":
        return cls(d.get("crs"), tuple(d.get("offset", (0.0, 0.0, 0.0))))


# --------------------------------------------------------------------------
# reconstruction


@dataclass
class Observations:
    """2D keypoints of one image; ``point_ids`` is -1 where untriangulated."""

    xy: np.ndarray
    point_ids: np.ndarray


@dataclass
class Reconstruction:
    cameras: dict[int, Camera] = field(default_factory=dict)
    images: dict[int, ImageRecord] = field(default_factory=dict)
    poses: dict[int, Pose] = field(default_factory=dict)
    point_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.uint8))
    errors: np.ndarray = field(default_factory=lambda: np.zeros(0))
    observations: dict[int, Observations] = field(default_factory=dict)
    frame: Frame = field(default_factory=Frame)

    @property
    def registered_ids(self) -> list[int]:
        return sorted(self.poses)

    def centers(self, ids=None) -> np.ndarray:
        ids = self.registered_ids if ids is None else ids
        return np.array([self.poses[i].center for i in ids]).reshape(-1, 3)

    def point_index(self, ids: np.ndarray) -> np.ndarray:
        """Row index in ``points`` for each point id (-1 if missing)."""
        ids = np.asarray(ids, dtype=np.int64)
        out = np.full(len(ids), -1, dtype=np.int64)
        if len(self.point_ids) == 0 or len(ids) == 0:
            return out
        order = np.argsort(self.point_ids, kind="stable")
        sorted_ids = self.point_ids[order]
        pos = np.clip(np.searchsorted(sorted_ids, ids), 0, len(sorted_ids) - 1)
        ok = sorted_ids[pos] == ids
        out[ok] = order[pos[ok]]
        return out

    def track_lengths(self) -> np.ndarray:
        counts = np.zeros(len(self.point_ids), dtype=np.int64)
        for obs in self.observations.values():
            idx = self.point_index(obs.point_ids[obs.point_ids >= 0])
            idx = idx[idx >= 0]
            np.add.at(counts, idx, 1)
        return counts

    def transform(self, s: float, R: np.ndarray, t: np.ndarray, frame: Frame) -> "Reconstruction":
        """Apply X' = s R X + t to points and poses; returns a new object."""
        R = np.asarray(R, dtype=np.float64)
        t = np.asarray(t, dtype=np.float64)
        poses = {}
        for i, p in self.poses.items():
            Rn = p.R @ R.T
            c = s * R @ p.center + t
            # camera-frame angular velocity is unchanged, the velocity scales with the model
            m = None if p.motion is None else np.r_[p.motion[:3], s * p.motion[3:]]
            poses[i] = Pose(Rn, -Rn @ c, m, p.readout)
        pts = s * self.points @ R.T + t if len(self.points) else self.points.copy()
        return Reconstruction(
            self.cameras, self.images, poses, self.point_ids.copy(), pts,
            self.colors.copy(), self.errors.copy(), self.observations, frame,
        )

    # -- persistence -----------------------------------------------------
    def save(self, directory: Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        meta = {
            "frame": self.frame.to_dict(),
            "cameras": [c.to_dict() for c in self.cameras.values()],
            "images": [im.to_dict() for im in self.images.values()],
            "poses": {str(i): p.to_dict() for i, p in self.poses.items()},
        }
        (d / "reconstruction.json").write_text(json.dumps(meta))
        obs_ids = np.array(sorted(self.observations), dtype=np.int64)
        lengths = np.array([len(self.observations[i].point_ids) for i in obs_ids], dtype=np.int64)
        xy = np.concatenate([self.observations[i].xy for i in obs_ids]) if len(obs_ids) else np.zeros((0, 2))
        pid = (
            np.concatenate([self.observations[i].point_ids for i in obs_ids])
            if len(obs_ids)
            else np.zeros(0, np.int64)
        )
        np.savez(
            d / "arrays.npz",
            point_ids=self.point_ids, points=self.points, colors=self.colors, errors=self.errors,
            obs_image_ids=obs_ids, obs_lengths=lengths, obs_xy=xy, obs_point_ids=pid,
        )

    @classmethod
    def load(cls, directory: Path) -> "Reconstruction":
        d = Path(directory)
        meta = json.loads((d / "reconstruction.json").read_text())
        with np.load(d / "arrays.npz") as f:
            a = {k: f[k] for k in f.files}  # each f[k] reads the array from the file again: once only
        obs = {}
        start = 0
        xy, pid = a["obs_xy"], a["obs_point_ids"]
        for i, n in zip(a["obs_image_ids"], a["obs_lengths"]):
            obs[int(i)] = Observations(xy[start : start + n], pid[start : start + n])
            start += n
        return cls(
            cameras={c["id"]: Camera.from_dict(c) for c in meta["cameras"]},
            images={im["id"]: ImageRecord.from_dict(im) for im in meta["images"]},
            poses={int(i): Pose.from_dict(p) for i, p in meta["poses"].items()},
            point_ids=a["point_ids"], points=a["points"], colors=a["colors"], errors=a["errors"],
            observations=obs, frame=Frame.from_dict(meta["frame"]),
        )


# --------------------------------------------------------------------------
# ground control


CONTROL_ROLES = ("gcp", "cp", "mtp")


@dataclass
class ControlPoint:
    name: str
    xyz: np.ndarray
    sigma: tuple[float, float, float] = (0.02, 0.02, 0.03)
    # "gcp" (used in adjustment), "cp" (check only) or "mtp": a manual tie point, marked in
    # the photos but without coordinates (xyz NaN), that ties photos the matching left loose
    role: str = "gcp"

    def __post_init__(self):
        xyz = [np.nan if v is None else v for v in np.asarray(self.xyz, dtype=object).reshape(3)]
        self.xyz = np.asarray(xyz, dtype=np.float64)
        if self.role not in CONTROL_ROLES:
            raise ValueError(f"control point role must be one of {CONTROL_ROLES}, got {self.role!r}")
        if self.role != "mtp" and not np.isfinite(self.xyz).all():
            raise ValueError(f"control point {self.name} has no coordinates; only tie points (mtp) may")

    @property
    def surveyed(self) -> bool:
        return self.role != "mtp"


@dataclass
class ControlObservation:
    point: str
    image: str
    uv: tuple[float, float]


@dataclass
class ControlSet:
    """Surveyed points in ``crs`` and their image measurements."""

    crs: str | None = None
    points: dict[str, ControlPoint] = field(default_factory=dict)
    observations: list[ControlObservation] = field(default_factory=list)

    def observations_of(self, name: str) -> list[ControlObservation]:
        return [o for o in self.observations if o.point == name]

    def surveyed(self) -> "ControlSet":
        """The points with coordinates (control and check points), without manual tie points."""
        pts = {n: p for n, p in self.points.items() if p.surveyed}
        return ControlSet(self.crs, pts, [o for o in self.observations if o.point in pts])

    @property
    def tie_points(self) -> list[str]:
        return [n for n, p in self.points.items() if p.role == "mtp"]

    def save(self, path: Path) -> None:
        data = {
            "crs": self.crs,
            "points": [
                {"name": p.name, "xyz": [float(v) if np.isfinite(v) else None for v in p.xyz],
                 "sigma": list(p.sigma), "role": p.role}
                for p in self.points.values()
            ],
            "observations": [{"point": o.point, "image": o.image, "uv": list(o.uv)} for o in self.observations],
        }
        Path(path).write_text(json.dumps(data, indent=1))

    @classmethod
    def load(cls, path: Path) -> "ControlSet":
        data = json.loads(Path(path).read_text())
        pts = {
            p["name"]: ControlPoint(p["name"], p["xyz"], tuple(p["sigma"]), p["role"]) for p in data["points"]
        }
        obs = [ControlObservation(o["point"], o["image"], tuple(o["uv"])) for o in data["observations"]]
        return cls(data.get("crs"), pts, obs)

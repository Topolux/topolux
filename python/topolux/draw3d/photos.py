"""Drawing on the photos: a click in a photo becomes a 3D point on the mesh, and a 3D point
is shown in every photo that sees it.

A pixel is turned into a ray with the photo's adjusted pose and lens model
(a rolling shutter photo uses the pose of the clicked row), and the ray is
cut with the mesh. The other way, a point is projected into the photos and
tested against the mesh, so a photo where a wall hides the point is
marked as hidden.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from topolux.core.camera import pixel_to_normalized
from topolux.core.rolling_shutter import pose_project, pose_view
from topolux.draw3d.index import MeshIndex, screen_snap


@dataclass
class View:
    """A point seen in one photo: pixel (u, v), and whether nothing hides it."""

    image_id: int
    name: str
    u: float
    v: float
    visible: bool
    distance: float  # camera to point (m)
    angle: float  # degrees between the view ray and the surface normal (0: looking straight at it)

    def to_dict(self) -> dict:
        return {"image": self.name, "image_id": self.image_id, "u": round(self.u, 2), "v": round(self.v, 2),
                "visible": self.visible, "distance_m": round(self.distance, 3), "angle_deg": round(self.angle, 1)}


@dataclass
class Pick:
    """A pixel turned into a point on the mesh."""

    point: np.ndarray
    face: int  # -1 when the point came from a snap to a corner or a drawn vertex
    distance: float
    image: str
    kind: str = "surface"  # see topolux.draw3d.index.SNAP_KINDS

    def to_dict(self) -> dict:
        return {"x": float(self.point[0]), "y": float(self.point[1]), "z": float(self.point[2]),
                "image": self.image, "distance_m": round(self.distance, 3), "face": self.face, "snap": self.kind}


class PhotoRays:
    """Rays of the oriented photos of a reconstruction, cut with a :class:`MeshIndex`."""

    def __init__(self, recon, index: MeshIndex):
        self.recon = recon
        self.index = index
        self.offset = np.asarray(recon.frame.offset, np.float64).reshape(3)
        self._by_name = {im.name: i for i, im in recon.images.items()}
        self._by_stem = {}
        for i, im in recon.images.items():
            self._by_stem.setdefault(im.name.rsplit("/", 1)[-1], i)

    def image_id(self, image) -> int:
        """Image id from an id, a stored name or a file name."""
        if isinstance(image, (int, np.integer)) and int(image) in self.recon.images:
            i = int(image)
        else:
            s = str(image).replace("\\", "/")
            i = self._by_name.get(s, self._by_stem.get(s.rsplit("/", 1)[-1]))
            if i is None:
                raise KeyError(f"no photo named {image!r}")
        if i not in self.recon.poses:
            raise KeyError(f"photo {self.recon.images[i].name!r} has no orientation")
        return i

    def name(self, image_id: int) -> str:
        return self.recon.images[image_id].name

    def camera(self, image_id: int):
        return self.recon.cameras[self.recon.images[image_id].camera_id]

    def ray(self, image, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
        """Absolute origin and unit direction of the ray through pixel (u, v)."""
        i = self.image_id(image)
        cam = self.camera(i)
        R, t = pose_view(self.recon.poses[i], cam, (u, v))
        xn = pixel_to_normalized(np.array([[u, v]], np.float64), cam.brown)[0]
        Rinv = np.linalg.inv(R)
        c = -Rinv @ t
        d = Rinv @ np.array([xn[0], xn[1], 1.0])
        return c + self.offset, d / np.linalg.norm(d)

    def project(self, image, points) -> tuple[np.ndarray, np.ndarray]:
        """Pixels (n, 2) and depths of absolute points in a photo (NaN where not projectable)."""
        i = self.image_id(image)
        P = np.asarray(points, np.float64).reshape(-1, 3) - self.offset
        return pose_project(P, self.recon.poses[i], self.camera(i))

    def center(self, image) -> np.ndarray:
        """Absolute camera centre of a photo (at its middle row for a rolling shutter)."""
        i = self.image_id(image)
        p = self.recon.poses[i]
        return -p.R.T @ p.t + self.offset

    def pick(self, image, u: float, v: float, snap_px: float = 0.0, drawings=(), corners=None) -> Pick | None:
        """The point of the mesh seen at pixel (u, v) of a photo, or None.

        With ``snap_px`` a drawn vertex or a visible mesh corner within that many
        pixels of the click is taken instead (``Pick.kind`` says which), and
        otherwise the hit moves to a drawn or mesh edge within the same reach.
        """
        i = self.image_id(image)
        name = self.name(i)
        if snap_px > 0:
            s = screen_snap(self.index, lambda P: self.project(i, P), self.center(i), (u, v), snap_px,
                            drawings, corners=corners)
            if s is not None:
                return Pick(s.point, -1, s.distance, name, s.kind)
        o, d = self.ray(i, u, v)
        pts, face, t = self.index.raycast(o, d)
        if face[0] < 0:
            return None
        pick = Pick(pts[0], int(face[0]), float(t[0]), name)
        if snap_px > 0:
            fx = float(self.camera(i).brown[0])
            s = self.index.snap(pick.point, snap_px * pick.distance / max(fx, 1.0), drawings)
            if s.kind != "surface":
                pick.point, pick.kind = s.point, s.kind
        return pick

    def views(self, point, images=None, margin: float = 0.0, tolerance: float | None = None,
              hidden: bool = False) -> list[View]:
        """Photos that see an absolute point, best first: nearest and most head-on.

        ``tolerance`` (m) is how far in front of the point the mesh may be hit
        before the point counts as hidden (default 0.05 m plus 0.2 % of the
        distance). With ``hidden`` the hidden ones are listed too, last.
        """
        P = np.asarray(point, np.float64).reshape(3)
        ids = [self.image_id(i) for i in images] if images is not None else self.recon.registered_ids
        Pl = (P - self.offset)[None]
        cands = []
        for i in ids:
            cam = self.camera(i)
            uv, z = pose_project(Pl, self.recon.poses[i], cam)
            u, v = float(uv[0, 0]), float(uv[0, 1])
            if not (z[0] > 0 and np.isfinite(u) and margin <= u <= cam.width - margin
                    and margin <= v <= cam.height - margin):
                continue
            c, _ = self.ray(i, u, v)
            cands.append((i, u, v, c))
        if not cands:
            return []
        C = np.array([c for *_, c in cands])
        D = P - C
        dist = np.linalg.norm(D, axis=1)
        _, face, t = self.index.raycast(C, D, tmax=float(dist.max()) * 2 + 1)
        tol = (0.05 + 0.002 * dist) if tolerance is None else np.full(len(dist), float(tolerance))
        visible = (face < 0) | ~(t < dist - tol)
        normals = self.index.face_normals()
        # surface normal at the point: the face the ray hit (when it reached the point)
        ang = np.full(len(cands), np.nan)
        hit = face >= 0
        if hit.any():
            n = normals[face[hit]]
            cosang = np.abs(np.einsum("ij,ij->i", n, D[hit] / dist[hit, None]))
            ang[hit] = np.degrees(np.arccos(np.clip(cosang, 0, 1)))
        out = [View(i, self.name(i), u, v, bool(vis), float(dd), float(a))
               for (i, u, v, _), vis, dd, a in zip(cands, visible, dist, ang)]
        out = [w for w in out if w.visible or hidden]
        # head-on and near first: the angle counts as extra distance
        out.sort(key=lambda w: (not w.visible, w.distance / max(np.cos(np.radians(min(np.nan_to_num(w.angle), 80))),
                                                                0.17)))
        return out

"""Marking ground control and check points in the photos, without any Qt import.

The desktop interface keeps a :class:`MarkingSession` while the user clicks
the points in the images. The session reads and writes the two control files
of the project (points and image measurements) and suggests, for a point,
which photos show it and where:

1. ``marks``: once the point is marked in two aligned photos, it is
   triangulated in the aligned model and projected into every other photo.
   This is the most precise prediction and needs no coordinates.
2. ``model``: with a georeferenced model from an earlier run, the surveyed
   coordinates are projected into every aligned photo. The points already
   marked measure the offset of a model georeferenced with the photo GPS,
   and a first mark of the point itself moves it onto that line of sight.
3. ``gps``: before any run, the photo positions, heights and gimbal angles
   of the EXIF/XMP tags give an approximate position in nadir photos, and the
   horizontal distance ranks the photos.

Pixel coordinates have their origin at the top-left corner of the image,
the same as in the observations file.
"""

from __future__ import annotations

import csv
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from topolux.core.model import ControlObservation, ControlPoint, ControlSet, Reconstruction

log = logging.getLogger(__name__)

ROLES = ("gcp", "cp", "mtp")
NADIR_PITCH = -60.0  # gimbal pitch (deg) up to which a photo counts as looking down


@dataclass
class Suggestion:
    image: str
    uv: tuple[float, float] | None  # predicted pixel position, None when only the distance is known
    source: str  # "marks", "model" or "gps"
    distance: float = 0.0  # ranking key: pixels from the image centre, or metres for "gps" without uv


@dataclass
class _Photo:
    name: str  # relative to the image folder, with forward slashes
    path: Path
    width: int = 0
    height: int = 0
    lat: float | None = None
    lon: float | None = None
    alt: float | None = None
    rel_alt: float | None = None
    gimbal: tuple[float, float, float] | None = None
    focal_px: float | None = None
    pp: tuple[float, float] | None = None


@dataclass
class MarkingSession:
    """Control points, their marks in the photos and the predictions."""

    image_dir: Path
    points: dict[str, ControlPoint] = field(default_factory=dict)
    crs: str | None = None
    marks: dict[tuple[str, str], tuple[float, float]] = field(default_factory=dict)  # (point, image) -> uv
    recon: Reconstruction | None = None
    photos: dict[str, _Photo] = field(default_factory=dict)
    dirty: bool = False

    # -- building ------------------------------------------------------------------
    @classmethod
    def open(cls, image_dir, points_file=None, observations_file=None, crs: str | None = None,
             model_dir=None, image_names=None, columns=None) -> "MarkingSession":
        s = cls(Path(image_dir), crs=crs)
        if points_file and Path(points_file).is_file():
            from topolux.io.control import read_control

            cs = read_control(points_file, observations_file if observations_file and Path(
                observations_file).is_file() else None, crs=crs, columns=columns)
            s.points = dict(cs.points)
            s.crs = cs.crs or crs
            s._add_observations(cs.observations)
        if model_dir is not None and (Path(model_dir) / "reconstruction.json").is_file():
            try:
                s.recon = Reconstruction.load(Path(model_dir))
            except Exception as exc:  # noqa: BLE001 - an old or broken model only loses the predictions
                log.warning("cannot read the aligned model in %s: %s", model_dir, exc)
        s._list_photos(image_names)
        s._rename_marks()
        s.dirty = False
        return s

    def _list_photos(self, names=None):
        if names is None:
            if self.recon is not None:
                names = [im.name for im in self.recon.images.values()]
            else:
                from topolux.io.formats import IMAGE_EXTENSIONS, drop_duplicates

                exts = {e.lower() for e in IMAGE_EXTENSIONS}
                files = drop_duplicates(sorted(p for p in self.image_dir.rglob("*") if p.is_file()
                                               and p.suffix.lower() in exts and not p.name.startswith(".")))
                names = [p.relative_to(self.image_dir).as_posix() for p in files]
        for n in names:
            n = str(n).replace("\\", "/")
            self.photos[n] = _Photo(n, self.image_dir / n)
        if self.recon is not None:
            for im in self.recon.images.values():
                p = self.photos.get(im.name)
                if p is not None:
                    p.width, p.height = im.width, im.height

    def _rename_marks(self):
        """Observations name images in many ways (full path, file name, stem): use the session's names."""
        from topolux.stages._util import match_name, name_index

        idx = name_index(list(self.photos))
        out = {}
        for (pt, img), uv in self.marks.items():
            out[(pt, match_name(img, idx) or img)] = uv
        self.marks = out

    def _add_observations(self, obs):
        for o in obs:
            self.marks[(o.point, str(o.image).replace("\\", "/"))] = (float(o.uv[0]), float(o.uv[1]))

    def load_metadata(self, names=None, threads: int = 8) -> None:
        """Read positions, heights, gimbal angles and focal lengths of the photos (for ``gps`` suggestions)."""
        from topolux.io.exif import initial_focal_px, read_many

        todo = [self.photos[n] for n in (names or self.photos) if n in self.photos and self.photos[n].lat is None]
        todo = [p for p in todo if p.path.is_file()]
        if not todo:
            return
        try:
            metas = read_many([p.path for p in todo], threads)
        except Exception as exc:  # noqa: BLE001 - unreadable files only lose their suggestions
            log.warning("cannot read the photo tags: %s", exc)
            return
        for p, m in zip(todo, metas):
            p.width = p.width or m.width
            p.height = p.height or m.height
            p.lat, p.lon, p.alt, p.gimbal = m.lat, m.lon, m.alt, m.gimbal
            try:
                p.rel_alt = float(m.xmp.get("RelativeAltitude")) if m.xmp.get("RelativeAltitude") else None
            except ValueError:
                p.rel_alt = None
            p.focal_px = initial_focal_px(m)[0] if m.width else None
            p.pp = m.principal_point

    # -- editing -------------------------------------------------------------------
    def set_mark(self, point: str, image: str, uv) -> None:
        self.marks[(point, image)] = (float(uv[0]), float(uv[1]))
        self.dirty = True

    def remove_mark(self, point: str, image: str) -> None:
        if self.marks.pop((point, image), None) is not None:
            self.dirty = True

    def marks_of(self, point: str) -> dict[str, tuple[float, float]]:
        return {img: uv for (pt, img), uv in self.marks.items() if pt == point}

    def set_role(self, point: str, role: str) -> None:
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        p = self.points[point]
        if p.role != role:
            if role != "mtp" and not np.isfinite(p.xyz).all():
                raise ValueError(f"{point} has no coordinates; a tie point cannot become a control or check point")
            self.points[point] = ControlPoint(p.name, p.xyz, tuple(p.sigma), role)
            self.dirty = True

    def add_tie_point(self, name: str | None = None) -> str:
        """New manual tie point (no coordinates); returns its name (MTP1, MTP2, ... when not given)."""
        if not name:
            k = 1
            while f"MTP{k}" in self.points:
                k += 1
            name = f"MTP{k}"
        if name in self.points:
            raise ValueError(f"a point named {name} exists")
        self.points[name] = ControlPoint(name, [np.nan] * 3, (0.0, 0.0, 0.0), "mtp")
        self.dirty = True
        return name

    def add_point(self, name: str, xyz, sigma=None, role: str = "gcp") -> str:
        """New surveyed point typed by hand (control or check point)."""
        name = (name or "").strip()
        if not name:
            raise ValueError("a point needs a name")
        if name in self.points:
            raise ValueError(f"a point named {name} exists")
        if role not in ("gcp", "cp"):
            raise ValueError("a point with coordinates is a control (gcp) or check (cp) point")
        sigma = tuple(float(v) for v in (sigma if sigma is not None else ControlPoint.sigma))
        if len(sigma) != 3 or not all(v > 0 and math.isfinite(v) for v in sigma):
            raise ValueError("accuracies must be three positive numbers")
        self.points[name] = ControlPoint(name, [np.nan if v is None else float(v) for v in xyz], sigma, role)
        self.dirty = True
        return name

    def edit_point(self, name: str, new_name: str | None = None, xyz=None, sigma=None,
                   role: str | None = None) -> str:
        """Change a point's name, coordinates, accuracy or role; its marks follow a new name.

        Coordinates given to a tie point make it a control point unless ``role`` says otherwise.
        Returns the point's name after the change.
        """
        p = self.points[name]
        new = (new_name if new_name is not None else name).strip()
        if not new:
            raise ValueError("a point needs a name")
        if new != name and new in self.points:
            raise ValueError(f"a point named {new} exists")
        coords = p.xyz if xyz is None else np.array([np.nan if v is None else float(v) for v in xyz])
        if role is None:
            role = "gcp" if p.role == "mtp" and xyz is not None and np.isfinite(coords).all() else p.role
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        if role == "mtp":
            coords = np.full(3, np.nan)
        elif not np.isfinite(coords).all():
            raise ValueError(f"{new} needs X, Y and Z to be a control or check point")
        sig = tuple(float(v) for v in (sigma if sigma is not None else p.sigma))
        if role == "mtp":
            sig = (0.0, 0.0, 0.0)
        elif sigma is None and p.role == "mtp":
            sig = ControlPoint.sigma
        elif len(sig) != 3 or not all(v > 0 and math.isfinite(v) for v in sig):
            raise ValueError("accuracies must be three positive numbers")
        point = ControlPoint(new, coords, sig, role)
        if new != name:
            self.points = {(new if k == name else k): (point if k == name else v) for k, v in self.points.items()}
            self.marks = {((new if pt == name else pt), img): uv for (pt, img), uv in self.marks.items()}
        else:
            self.points[name] = point
        self.dirty = True
        return new

    def import_points(self, path, crs: str | None = None, fmt: str = "auto", columns=None) -> int:
        """Add or replace points from a file; marks of points that stay are kept. Returns the count read.

        ``columns`` names the field of each column when the file's header cannot be read
        (see :func:`topolux.io.control.read_points_csv`)."""
        from topolux.io.control import read_control

        cs = read_control(path, None, fmt, crs=crs, columns=columns)
        if cs.crs:
            self.crs = cs.crs
        elif crs:
            self.crs = crs
        self.points.update(cs.points)
        self._add_observations(cs.observations)  # gcp_list files carry their measurements
        self._rename_marks()
        self.dirty = True
        return len(cs.points)

    def remove_point(self, name: str) -> None:
        self.points.pop(name, None)
        self.marks = {k: v for k, v in self.marks.items() if k[0] != name}
        self.dirty = True

    def control_set(self) -> ControlSet:
        obs = [ControlObservation(pt, img, uv) for (pt, img), uv in sorted(self.marks.items()) if pt in self.points]
        return ControlSet(self.crs, dict(self.points), obs)

    def save(self, points_file, observations_file) -> None:
        write_points_csv(points_file, self.points.values())
        write_observations_csv(observations_file, self.control_set().observations)
        self.dirty = False

    # -- predictions -------------------------------------------------------------------
    def _registered(self) -> dict[str, int]:
        if self.recon is None:
            return {}
        return {im.name: i for i, im in self.recon.images.items() if i in self.recon.poses}

    def _project_all(self, X: np.ndarray, source: str, skip=()) -> list[Suggestion]:
        from topolux.core.rolling_shutter import pose_project

        out = []
        for name, iid in self._registered().items():
            if name in skip:
                continue
            im = self.recon.images[iid]
            pose = self.recon.poses[iid]
            uv, depth = pose_project(X.reshape(1, 3), pose, self.recon.cameras[im.camera_id])
            u, v = uv[0]
            if not (np.isfinite(u) and np.isfinite(v)) or depth[0] <= 0:
                continue
            w, h = im.width or self.recon.cameras[im.camera_id].width, im.height or self.recon.cameras[
                im.camera_id].height
            if 0 <= u < w and 0 <= v < h:
                out.append(Suggestion(name, (float(u), float(v)), source, float(math.hypot(u - w / 2, v - h / 2))))
        return out

    def triangulated(self, point: str):
        """(X in the model frame, reprojection errors px, images) from the marks, or None."""
        from topolux.core.rolling_shutter import pose_view
        from topolux.georef.triangulate import triangulate

        reg = self._registered()
        views, uvs, names = [], [], []
        for img, uv in self.marks_of(point).items():
            iid = reg.get(img)
            if iid is None:
                continue
            im = self.recon.images[iid]
            p = self.recon.poses[iid]
            cam = self.recon.cameras[im.camera_id]
            views.append((cam.brown, *pose_view(p, cam, uv)))
            uvs.append(uv)
            names.append(img)
        if len(views) < 2:
            return None
        X, errs = triangulate(views, uvs)
        return X, errs, names

    def mark_errors(self, point: str) -> dict[str, float]:
        """Reprojection error (px) of each mark of a point that is marked in two or more aligned photos."""
        t = self.triangulated(point)
        if t is None:
            return {}
        _, errs, names = t
        return {n: float(e) for n, e in zip(names, errs)}

    def _one_mark(self, point: str, X: np.ndarray) -> np.ndarray | None:
        """The point of the ray through a single mark that is closest to the surveyed point.

        A model georeferenced with consumer GPS can be off by metres; one mark
        moves the prediction onto the right line of sight, which removes most
        of the horizontal offset in the other photos.
        """
        from topolux.core.camera import pixel_to_normalized

        reg = self._registered()
        for img, uv in self.marks_of(point).items():
            iid = reg.get(img)
            if iid is None:
                continue
            im = self.recon.images[iid]
            pose = self.recon.poses[iid]
            xn = pixel_to_normalized(np.asarray(uv, float).reshape(1, 2), self.recon.cameras[im.camera_id].brown)[0]
            d = pose.R.T @ np.array([xn[0], xn[1], 1.0])
            d /= np.linalg.norm(d)
            C = -pose.R.T @ pose.t
            return C + d * float(np.dot(X - C, d))
        return None

    def _model_xyz(self, point: str) -> np.ndarray | None:
        """Surveyed coordinates of a point in the frame of a georeferenced model."""
        if self.recon is None or not self.recon.frame.is_georeferenced or not self.points[point].surveyed:
            return None
        xyz = np.asarray(self.points[point].xyz, float).reshape(1, 3)
        src = self.crs or self.recon.frame.crs
        if src != self.recon.frame.crs:
            from topolux.georef import crs as crsmod

            try:
                xyz = crsmod.transform(xyz, src, self.recon.frame.crs)
            except Exception:  # noqa: BLE001 - an unknown CRS only loses this suggestion
                return None
        return xyz[0] - np.asarray(self.recon.frame.offset)

    def _model_shift(self, skip: str | None = None) -> np.ndarray:
        """Mean offset between the marked (triangulated) and the surveyed points in the model frame.

        A model georeferenced with the photo GPS carries its bias (metres for
        consumer receivers); the points already marked in two photos measure it.
        """
        d = []
        for name in self.points:
            if name == skip:
                continue
            X = self._model_xyz(name)
            t = self.triangulated(name) if X is not None else None
            if t is not None:
                d.append(t[0] - X)
        if not d:
            return np.zeros(3)
        d = np.asarray(d)
        return np.median(d, axis=0) if len(d) >= 3 else d.mean(axis=0)

    def _lat_lon_h(self, point: str):
        if not self.crs or not self.points[point].surveyed:
            return None
        from topolux.georef import crs as crsmod

        try:
            xyz = np.asarray(self.points[point].xyz, float).reshape(1, 3)
            llh = crsmod.transform(xyz, self.crs, "EPSG:4979")[0]
        except Exception:  # noqa: BLE001
            return None
        return float(llh[0]), float(llh[1]), float(xyz[0, 2])

    def _gps(self, point: str, skip=()) -> list[Suggestion]:
        llh = self._lat_lon_h(point)
        if llh is None:
            return []
        lat0, lon0, h0 = llh
        k_lat = 111_320.0
        k_lon = 111_320.0 * math.cos(math.radians(lat0))
        out = []
        for p in self.photos.values():
            if p.name in skip or p.lat is None or p.lon is None:
                continue
            de, dn = (lon0 - p.lon) * k_lon, (lat0 - p.lat) * k_lat  # point relative to the camera
            dist = math.hypot(de, dn)
            uv = None
            height = p.alt - h0 if p.alt is not None else None
            if height is None or height < 2.0:
                height = p.rel_alt
            if (p.gimbal is not None and p.gimbal[1] <= NADIR_PITCH and height and height > 2.0 and p.focal_px
                    and p.width and p.height):
                yaw = math.radians(p.gimbal[0])
                right = de * math.cos(yaw) - dn * math.sin(yaw)  # along the image x axis
                down = -de * math.sin(yaw) - dn * math.cos(yaw)  # along the image y axis
                cx, cy = p.pp or (p.width / 2, p.height / 2)
                u, v = cx + p.focal_px * right / height, cy + p.focal_px * down / height
                if not (0 <= u < p.width and 0 <= v < p.height):
                    continue
                uv = (u, v)
                dist = math.hypot(u - p.width / 2, v - p.height / 2)
            elif height and p.focal_px and p.width:
                # oblique or no gimbal tags: keep photos whose ground footprint may hold the point
                if dist > 1.5 * height * max(p.width, p.height) / (2 * p.focal_px):
                    continue
            out.append(Suggestion(p.name, uv, "gps", dist))
        return out

    def suggestions(self, point: str, limit: int | None = None) -> list[Suggestion]:
        """Photos that should show ``point``, best first; photos where it is marked are left out."""
        if point not in self.points:
            return []
        marked = set(self.marks_of(point))
        sug: list[Suggestion] = []
        t = self.triangulated(point) if self.recon is not None else None
        if t is not None:
            sug = self._project_all(t[0], "marks", marked)
        else:
            X = self._model_xyz(point)
            if X is not None:
                X = X + self._model_shift(skip=point)
                one = self._one_mark(point, X)
                sug = self._project_all(X if one is None else one, "model", marked)
        if not sug:
            sug = self._gps(point, marked)
        sug.sort(key=lambda s: (s.uv is None, s.distance))
        return sug[:limit] if limit else sug

    def summary(self) -> dict:
        roles = [p.role for p in self.points.values()]
        n = {p: len(self.marks_of(p)) for p in self.points}
        return {"points": len(self.points), "gcp": roles.count("gcp"), "cp": roles.count("cp"),
                "mtp": roles.count("mtp"),
                "marks": sum(n.values()), "usable": sum(1 for v in n.values() if v >= 2)}


def write_points_csv(path, points) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "x", "y", "z", "sx", "sy", "sz", "role"])
        for p in points:
            x, y, z = (f"{float(c):.4f}" if np.isfinite(c) else "" for c in p.xyz)
            sx, sy, sz = (float(c) for c in p.sigma)
            w.writerow([p.name, x, y, z, f"{sx:g}", f"{sy:g}", f"{sz:g}", p.role])


def write_observations_csv(path, observations) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["point", "image", "u", "v"])
        for o in observations:
            w.writerow([o.point, o.image, f"{o.uv[0]:.2f}", f"{o.uv[1]:.2f}"])


__all__ = ["MarkingSession", "Suggestion", "write_observations_csv", "write_points_csv"]

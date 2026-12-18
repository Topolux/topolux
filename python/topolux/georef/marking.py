"""Marking ground control and check points in the photos, without any Qt import.

The desktop interface keeps a :class:`MarkingSession` while the user clicks
the points in the images. The session reads and writes the two control files
of the project (points and image measurements) and suggests, for a point,
which photos show it and where:

1. ``marks``: once the point is marked in two aligned photos, it is
   triangulated in the aligned model and projected into every other photo.
   This is the most precise prediction and needs no coordinates.
1b. ``ray``: once the point is marked in one aligned photo, its line of sight
   meets the surface of the aligned model (its tie points) at the target, and
   that point is projected into every other photo. It needs neither
   coordinates nor a georeferenced model, and the photo GPS heights do not
   matter.
2. ``model``: with a georeferenced model from an earlier run, the surveyed
   coordinates are projected into every aligned photo. The points already
   marked measure the offset of a model georeferenced with the photo GPS,
   and a first mark of the point itself moves it onto that line of sight.
3. ``gps``: before any run, the photo positions, heights and gimbal angles
   of the EXIF/XMP tags give an approximate position in nadir photos, and the
   horizontal distance ranks the photos. Without a usable height or gimbal
   angle only the nearest photos are listed.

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
MARK_WARN_PX = 4.0  # a mark further than this (and than the expected area) from its prediction is flagged
GPS_SIGMA = 5.0  # m, horizontal accuracy of photo positions when the model stores none
GPS_NEAREST = 20  # photos listed by distance alone when their tags give no footprint
MIN_RADIUS_PX = 6.0  # smallest expected area drawn around a prediction
RAY_POINTS = 12  # tie points closest to the line of sight of a single mark that give its depth
RAY_MIN_POINTS = 6
RAY_MAX_ANGLE = 0.035  # rad (2 degrees): tie points further from the line are not used


def ground_height(P: np.ndarray, xy) -> float | None:
    """Height of the ground at ``xy`` from points ``P`` (N x 3) around it, or ``None`` with too few.

    A plane through the nearest points, fitted again without those above it
    (cars, plants, walls); the search grows from 1 to 8 m until 12 points are found.
    """
    xy = np.asarray(xy, float)
    d2 = np.sum((P[:, :2] - xy[:2]) ** 2, axis=1)
    for r in (1.0, 2.0, 4.0, 8.0):
        near = P[d2 <= r * r]
        if len(near) >= 12:
            keep = np.ones(len(near), bool)
            for _ in range(3):
                A = np.c_[near[keep, :2] - xy[:2], np.ones(keep.sum())]
                coef = np.linalg.lstsq(A, near[keep, 2], rcond=None)[0]
                res = near[:, 2] - (np.c_[near[:, :2] - xy[:2], np.ones(len(near))] @ coef)
                tol = max(3.0 * 1.4826 * float(np.median(np.abs(res[keep]))), 0.05)
                new = res < tol
                if new.sum() < 6 or (new == keep).all():
                    break
                keep = new
            return float(coef[2])
    return None


@dataclass
class Suggestion:
    image: str
    uv: tuple[float, float] | None  # predicted pixel position, None when only the distance is known
    source: str  # "marks", "ray" (one mark), "model" or "gps"
    distance: float = 0.0  # ranking key: pixels from the image centre, or metres for "gps" without uv
    radius: float | None = None  # px: the point lies inside this circle around uv with about 95 % confidence


@dataclass
class MarkCheck:
    """How one mark of a point agrees with the rest."""

    error: float | None = None  # reprojection error (px) of the mark after triangulating all marks
    deviation: float | None = None  # px from where the other marks (or the model) put the point
    radius: float | None = None  # expected area (px) of that prediction
    source: str = ""  # source of that prediction
    others: bool = False  # the prediction comes from other marks of the point
    flagged: bool = False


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
    _height_cache: tuple | None = field(default=None, repr=False, compare=False)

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
                from topolux.core.outputs import walk_files
                from topolux.io.formats import IMAGE_EXTENSIONS, drop_duplicates

                exts = {e.lower() for e in IMAGE_EXTENSIONS}
                files = drop_duplicates(sorted(p for p in walk_files(self.image_dir, True)
                                               if p.suffix.lower() in exts and not p.name.startswith(".")))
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

    def _project_all(self, X: np.ndarray, source: str, skip=(), sigma_m: tuple[float, float] | None = None,
                     radius_px: float | None = None, only: str | None = None) -> list[Suggestion]:
        """Project a model point into the registered photos.

        The expected area is ``radius_px`` when given, else two times the
        horizontal and vertical accuracy ``sigma_m`` (metres) seen at the depth of
        the point in each photo; a height error moves the point along the line
        from the image centre, more the further it is from the centre.
        """
        from topolux.core.rolling_shutter import pose_project

        out = []
        for name, iid in self._registered().items():
            if name in skip or (only is not None and name != only):
                continue
            im = self.recon.images[iid]
            pose = self.recon.poses[iid]
            cam = self.recon.cameras[im.camera_id]
            uv, depth = pose_project(X.reshape(1, 3), pose, cam)
            u, v = uv[0]
            if not (np.isfinite(u) and np.isfinite(v)) or depth[0] <= 0:
                continue
            w, h = im.width or cam.width, im.height or cam.height
            if 0 <= u < w and 0 <= v < h:
                r = radius_px
                if r is None and sigma_m is not None:
                    f = float(cam.brown[0])
                    off = math.hypot(u - float(cam.brown[2]), v - float(cam.brown[3])) / f  # tan of the view angle
                    r = 2.0 * math.hypot(sigma_m[0], sigma_m[1] * off) * f / float(depth[0])
                if r is not None:
                    r = float(min(max(r, MIN_RADIUS_PX), 0.5 * max(w, h)))
                out.append(Suggestion(name, (float(u), float(v)), source, float(math.hypot(u - w / 2, v - h / 2)),
                                      r))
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

    def check_points(self) -> dict:
        """Which of the surveyed points marked in two or more photos agree with each other.

        See :func:`topolux.georef.solve.check_control`; needs four such points.
        """
        from topolux.georef.solve import check_control

        names, model, surveyed, sigma = [], [], [], []
        if self.recon is None:
            return {"n": 0}
        for name, p in self.points.items():
            Y = self._model_xyz(name)
            t = self.triangulated(name) if Y is not None else None
            if t is not None:
                names.append(name)
                model.append(t[0])
                surveyed.append(Y)
                sigma.append(p.sigma)
        if len(names) < 4:
            return {"n": len(names)}
        return check_control(names, np.asarray(model), np.asarray(surveyed), np.asarray(sigma))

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

    def _mark_ray(self, point: str):
        """(camera centre, unit direction) of the line of sight through the only mark of ``point``, or None."""
        from topolux.core.camera import pixel_to_normalized

        reg = self._registered()
        marks = [(img, uv) for img, uv in self.marks_of(point).items() if img in reg]
        if len(marks) != 1:
            return None
        img, uv = marks[0]
        im = self.recon.images[reg[img]]
        pose = self.recon.poses[reg[img]]
        xn = pixel_to_normalized(np.asarray(uv, float).reshape(1, 2), self.recon.cameras[im.camera_id].brown)[0]
        d = pose.R.T @ np.array([xn[0], xn[1], 1.0])
        return -pose.R.T @ pose.t, d / np.linalg.norm(d)

    def _ray_hit(self, C: np.ndarray, d: np.ndarray) -> tuple[float, float] | None:
        """Distance along a line of sight to the surface of the aligned model, and its spread (m).

        The tie points closest in angle to the line give the depth (their median):
        a target is where the line meets the model, whatever the georeferencing.
        """
        P = self._ground_points()
        if P is None:
            return None
        V = P - C
        t = V @ d
        ok = t > 0
        if ok.sum() < RAY_MIN_POINTS:
            return None
        V, t = V[ok], t[ok]
        ang = np.linalg.norm(V - t[:, None] * d, axis=1) / t
        near = np.argsort(ang)[:RAY_POINTS]
        near = near[ang[near] < RAY_MAX_ANGLE]
        if len(near) < RAY_MIN_POINTS:
            return None
        if abs(d[2]) > 0.5:
            # a steep line: where it crosses the height of each point, so a sloping
            # cone around the line does not blur the depth
            depth = V[near, 2] / d[2]
        else:
            depth = t[near]
        depth = depth[depth > 0]
        if len(depth) < RAY_MIN_POINTS:
            return None
        med = float(np.median(depth))
        spread = float(1.4826 * np.median(np.abs(depth - med)))
        return med, spread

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
        out: list[Suggestion] = []
        loose: list[Suggestion] = []
        for p in self.photos.values():
            if p.name in skip or p.lat is None or p.lon is None:
                continue
            de, dn = (lon0 - p.lon) * k_lon, (lat0 - p.lat) * k_lat  # point relative to the camera
            dist = math.hypot(de, dn)
            uv = radius = None
            height = p.alt - h0 if p.alt is not None else None
            if height is None or height < 2.0:
                height = p.rel_alt
            if height is not None and height < 2.0:
                height = None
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
                radius = min(max(2.0 * GPS_SIGMA * p.focal_px / height, MIN_RADIUS_PX), 0.5 * max(p.width, p.height))
            elif height and p.focal_px and p.width:
                # oblique or no gimbal tags: keep photos whose ground footprint may hold the point
                if dist > 1.5 * height * max(p.width, p.height) / (2 * p.focal_px):
                    continue
            else:
                # no height above the point: only the distance is known, so keep the nearest photos
                loose.append(Suggestion(p.name, None, "gps", dist, None))
                continue
            out.append(Suggestion(p.name, uv, "gps", dist, radius))
        loose.sort(key=lambda x: x.distance)
        return out + loose[:GPS_NEAREST]

    def gps_problem(self, point: str) -> str | None:
        """Why the photo positions cannot suggest photos for ``point`` before an alignment, or None.

        ``"tie"``: the point has no coordinates; ``"crs"``: its coordinates cannot be placed on the
        earth (no or unknown coordinate system); ``"positions"``: no photo has a GPS position (after
        :meth:`load_metadata`); ``"far"``: no photo position is near the point.
        """
        if point not in self.points:
            return None
        if not self.points[point].surveyed:
            return "tie"
        if self._lat_lon_h(point) is None:
            return "crs"
        if not any(p.lat is not None for p in self.photos.values()):
            return "positions"
        if not self._gps(point):
            return "far"
        return None

    def georef_sigma(self) -> tuple[float, float]:
        """Horizontal and vertical accuracy (m, one sigma) of the georeferencing of the aligned model.

        Taken from the position priors of the photos; a model without priors is
        taken as georeferenced with consumer GPS.
        """
        sig = []
        if self.recon is not None:
            sig = [(math.hypot(im.prior.sigma[0], im.prior.sigma[1]) / math.sqrt(2.0), im.prior.sigma[2])
                   for i, im in self.recon.images.items() if i in self.recon.poses and im.prior is not None]
        if not sig:
            return GPS_SIGMA, 2.0 * GPS_SIGMA
        sig = np.asarray(sig, float)
        return float(np.median(sig[:, 0])), float(np.median(sig[:, 1]))

    def _ground_height(self, xy: np.ndarray) -> float | None:
        """Height of the ground of the aligned model at ``xy`` (model frame), from its tie points."""
        P = self._ground_points()
        return None if P is None else ground_height(P, xy)

    def _ground_points(self) -> np.ndarray | None:
        if self.recon is None or len(self.recon.points) < 50:
            return None
        P = self.recon.points
        if len(P) > 200_000:
            P = P[:: len(P) // 200_000 + 1]
        return np.asarray(P, float)

    def height_offset(self, skip: str | None = None) -> tuple[float, float, int] | None:
        """Vertical offset (m) between the aligned model and the surveyed heights, its spread and the count.

        Control targets lie on the ground, so the height of the model's tie points
        around each surveyed point, minus its surveyed height, measures the
        vertical bias of a model georeferenced with photo GPS (barometric or
        ellipsoidal heights against the heights of the survey). No mark is needed.
        """
        key = (skip, tuple((n, tuple(np.round(p.xyz, 4))) for n, p in sorted(self.points.items())))
        if self._height_cache is not None and self._height_cache[0] == key:
            return self._height_cache[1]
        dz = []
        for name in self.points:
            if name == skip:
                continue
            X = self._model_xyz(name)
            if X is None:
                continue
            g = self._ground_height(X)
            if g is not None:
                dz.append(g - X[2])
        out = None
        if dz:
            dz = np.asarray(dz)
            med = float(np.median(dz))
            spread = float(1.4826 * np.median(np.abs(dz - med))) if len(dz) >= 3 else 0.0
            out = (med, spread, len(dz))
        self._height_cache = (key, out)
        return out

    def _correction(self, point: str, X: np.ndarray) -> tuple[np.ndarray, float, float]:
        """The surveyed point moved into the aligned model, with its horizontal and vertical accuracy (m).

        Points marked in two or more photos measure how the model sits against
        the survey: three or more give a similarity (shift, rotation, scale), fewer
        a shift. Without marked points the ground of the model gives the height
        offset, and the horizontal accuracy is that of the photo GPS.
        """
        src, dst, names = [], [], []
        for name in self.points:
            if name == point:
                continue
            Y = self._model_xyz(name)
            t = self.triangulated(name) if Y is not None else None
            if t is not None:
                src.append(Y)
                dst.append(t[0])
                names.append(name)
        if len(src) >= 4:
            # a point marked on the wrong target would pull every prediction off
            from topolux.georef.solve import check_control

            bad = set(check_control(names, np.asarray(dst), np.asarray(src)).get("suspects") or ())
            if bad:
                src = [y for y, n in zip(src, names) if n not in bad]
                dst = [x for x, n in zip(dst, names) if n not in bad]
        h_sig, v_sig = self.georef_sigma()
        own = self.points[point].sigma if self.points[point].surveyed else (0.0, 0.0, 0.0)
        own_h, own_v = float(np.hypot(own[0], own[1])), float(own[2])
        if len(src) >= 3:
            from topolux.georef.helmert import _non_degenerate, umeyama

            src, dst = np.asarray(src), np.asarray(dst)
            if len(src) > 3 or _non_degenerate(src[:3]):
                sim = umeyama(src, dst)
                res = dst - (sim.s * src @ sim.R.T + sim.t)
                dof = 3 * len(src) - 7  # seven parameters of a similarity
                eh = float(np.sqrt(1.5 * np.sum(res[:, :2] ** 2) / dof))
                ev = float(np.sqrt(1.5 * np.sum(res[:, 2] ** 2) / dof))
                Xc = sim.s * sim.R @ X + sim.t
                return Xc, math.hypot(max(eh, 0.05), own_h), math.hypot(max(ev, 0.05), own_v)
        if src:
            d = np.asarray(dst) - np.asarray(src)
            shift = np.median(d, axis=0) if len(d) >= 3 else d.mean(axis=0)
            if len(d) >= 2:
                eh = float(np.sqrt(np.mean(np.sum((d[:, :2] - shift[:2]) ** 2, axis=1))))
                ev = float(np.sqrt(np.mean((d[:, 2] - shift[2]) ** 2)))
                eh, ev = max(eh, 0.05), max(ev, 0.05)
            else:
                eh, ev = 0.5 * h_sig, 0.5 * v_sig
            return X + shift, math.hypot(eh, own_h), math.hypot(ev, own_v)
        off = self.height_offset(skip=point)
        if off is not None:
            dz, spread, n = off
            ev = max(spread, 0.5) if n >= 3 else max(0.25 * v_sig, 1.0)
            return X + np.array([0.0, 0.0, dz]), math.hypot(h_sig, own_h), math.hypot(ev, own_v)
        return X, math.hypot(h_sig, own_h), math.hypot(v_sig, own_v)

    def _suggest(self, point: str, only: str | None = None) -> list[Suggestion]:
        marked = set(self.marks_of(point))
        sug: list[Suggestion] = []
        t = self.triangulated(point) if self.recon is not None else None
        if t is not None:
            rms = float(np.sqrt(np.mean(np.square(t[1])))) if len(t[1]) else 0.0
            sug = self._project_all(t[0], "marks", marked, radius_px=max(3.0 * rms, MIN_RADIUS_PX), only=only)
        else:
            ray = self._mark_ray(point) if self.recon is not None else None
            hit = self._ray_hit(*ray) if ray is not None else None
            if hit is not None:
                # one mark: the point is where its line of sight meets the model
                C, d = ray
                depth, spread = hit
                dt = max(spread, 0.01 * depth, 0.1)
                sh = max(dt * math.sqrt(max(0.0, 1.0 - d[2] ** 2)), 0.1)
                sug = self._project_all(C + depth * d, "ray", marked, sigma_m=(sh, max(dt * abs(d[2]), 0.1)),
                                        only=only)
            else:
                X = self._model_xyz(point)
                if X is not None:
                    X, sh, sv = self._correction(point, X)
                    one = self._one_mark(point, X)
                    sug = self._project_all(X if one is None else one, "model", marked,
                                            sigma_m=(sh, sv), only=only)
        if not sug:
            sug = [x for x in self._gps(point, marked) if only is None or x.image == only]
        return sug

    def suggestions(self, point: str, limit: int | None = None) -> list[Suggestion]:
        """Photos that should show ``point``, best first; photos where it is marked are left out."""
        if point not in self.points:
            return []
        sug = self._suggest(point)
        sug.sort(key=lambda s: (s.uv is None, s.distance))
        return sug[:limit] if limit else sug

    def expected(self, point: str, image: str, alone: bool = False) -> Suggestion | None:
        """Where ``point`` should be in ``image``, leaving out its mark there (``alone``: all its marks)."""
        if point not in self.points:
            return None
        keep = {k: v for k, v in self.marks.items() if k[0] == point and (alone or k[1] == image)}
        for k in keep:
            del self.marks[k]
        try:
            return next((x for x in self._suggest(point, only=image) if x.uv is not None), None)
        finally:
            self.marks.update(keep)

    def check_marks(self, point: str) -> dict[str, MarkCheck]:
        """Each mark of ``point`` against the other marks, or against the model for a first mark.

        A mark is flagged when it lies outside the expected area of the prediction
        made without it (and more than ``MARK_WARN_PX`` away): it is probably on
        another target, or the other mark is.
        """
        marks = self.marks_of(point)
        errs = self.mark_errors(point) if self.recon is not None else {}
        out = {}
        reg = self._registered()
        for img, uv in marks.items():
            c = MarkCheck(error=errs.get(img))
            e = self.expected(point, img)
            if e is not None and e.source != "gps":
                c.others = e.source == "marks" or any(o != img and o in reg for o in marks)
                c.deviation = float(math.hypot(uv[0] - e.uv[0], uv[1] - e.uv[1]))
                c.radius, c.source = e.radius, e.source
                c.flagged = c.deviation > max(MARK_WARN_PX, c.radius or 0.0)
            out[img] = c
        return out

    def epipolar(self, point: str, image: str, samples: int = 96) -> np.ndarray | None:
        """Pixels (k, 2) in ``image`` of the line of sight through the only mark of ``point``, or None."""
        if self.recon is None:
            return None
        reg = self._registered()
        marks = {img: uv for img, uv in self.marks_of(point).items() if img in reg and img != image}
        if len(marks) != 1 or image not in reg or len(self.marks_of(point)) != 1:
            return None
        from topolux.core.camera import pixel_to_normalized
        from topolux.core.rolling_shutter import pose_project

        (src, uv), = marks.items()
        im = self.recon.images[reg[src]]
        pose = self.recon.poses[reg[src]]
        xn = pixel_to_normalized(np.asarray(uv, float).reshape(1, 2), self.recon.cameras[im.camera_id].brown)[0]
        d = pose.R.T @ np.array([xn[0], xn[1], 1.0])
        d /= np.linalg.norm(d)
        C = -pose.R.T @ pose.t
        near, far = self._depth_range(C, d, point)
        depths = np.geomspace(near, far, samples)
        P = C + depths[:, None] * d
        tim = self.recon.images[reg[image]]
        cam = self.recon.cameras[tim.camera_id]
        px, z = pose_project(P, self.recon.poses[reg[image]], cam)
        w, h = tim.width or cam.width, tim.height or cam.height
        ok = np.isfinite(px).all(axis=1) & (z > 0)
        ok &= (px[:, 0] > -w) & (px[:, 0] < 2 * w) & (px[:, 1] > -h) & (px[:, 1] < 2 * h)
        inside = ok & (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
        if inside.sum() < 2:
            return None
        return px[ok]

    def _depth_range(self, C: np.ndarray, d: np.ndarray, point: str) -> tuple[float, float]:
        """Distances along a ray where the scene can be: from the model points, else the surveyed point."""
        if len(self.recon.points):
            P = self.recon.points
            if len(P) > 20000:
                P = P[:: len(P) // 20000 + 1]
            t = (P - C) @ d
            t = t[t > 0]
            if len(t) >= 10:
                lo, hi = np.percentile(t, [1, 99])
                return max(float(lo) * 0.5, 1e-3), float(hi) * 2.0
        X = self._model_xyz(point)
        if X is not None:
            r = float(np.linalg.norm(X - C))
            if r > 0:
                return r / 3.0, r * 3.0
        cs = self.recon.centers()
        b = float(np.median(np.linalg.norm(cs - cs.mean(axis=0), axis=1))) if len(cs) > 1 else 1.0
        return max(b, 1e-3) * 0.5, max(b, 1e-3) * 100.0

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

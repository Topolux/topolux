"""Readers for ground control and check points.

Two formats are built in:

``csv``
    Points file with header ``name, x, y, z`` and optional ``sx, sy, sz``
    and ``role`` (``gcp``, ``cp`` or ``mtp`` for a manual tie point, whose
    coordinates stay empty) columns, plus an observations file
    with header ``point, image, u, v`` (pixel coordinates, origin at the
    top-left corner of the image).

``gcp_list``
    The widely used ``gcp_list.txt`` layout: the first line is the CRS,
    then one line per image measurement ``x y z u v image [name]``.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np

from topolux.core.model import ControlObservation, ControlPoint, ControlSet
from topolux.core.registry import CONTROL_READERS
from topolux.io.positions import _sniff_rows

log = logging.getLogger(__name__)

_ROLE_WORDS = {"gcp": "gcp", "control": "gcp", "cp": "cp", "check": "cp", "checkpoint": "cp", "chk": "cp",
               "mtp": "mtp", "tie": "mtp", "tiepoint": "mtp", "manual": "mtp"}

# What a column of a points file can hold; ``""`` leaves a column out.
POINT_FIELDS = ("name", "x", "y", "z", "lon", "lat", "sx", "sy", "sz", "role")

# Header words for each field, compared without case, spaces, punctuation or a unit suffix
# such as "(m)": "Easting (m)", "EASTING" and "easting_m" all mean easting.
POINT_ALIASES: dict[str, tuple[str, ...]] = {
    "name": ("name", "id", "point", "label", "gcp", "pointid", "point_id", "pointname", "point_name", "pt",
             "station", "marker", "target", "gcpname", "gcp_name", "gcpid", "gcp_id", "no", "number"),
    "x": ("x", "e", "east", "easting", "eastings", "xcoord", "x_coord", "coordx", "coord_x"),
    "y": ("y", "n", "north", "northing", "northings", "ycoord", "y_coord", "coordy", "coord_y"),
    "z": ("z", "h", "height", "elevation", "elev", "alt", "altitude", "ellh", "ellipsoidal_height",
          "orthometric_height", "zcoord", "z_coord", "coordz", "coord_z", "up"),
    "lon": ("lon", "long", "longitude", "lng", "lambda"),
    "lat": ("lat", "latitude", "phi"),
    "sx": ("sx", "std_x", "sigma_x", "sde", "std_e", "sigma_e", "acc_x", "accuracy_x", "x_accuracy"),
    "sy": ("sy", "std_y", "sigma_y", "sdn", "std_n", "sigma_n", "acc_y", "accuracy_y", "y_accuracy"),
    "sz": ("sz", "std_z", "sigma_z", "sdu", "std_u", "sigma_u", "std_h", "sigma_h", "acc_z", "accuracy_z",
           "z_accuracy"),
    "role": ("role", "type", "kind", "use"),
}

_UNIT = re.compile(r"_(m|meter|meters|metre|metres|deg|degree|degrees)$")


class ColumnsError(ValueError):
    """The columns of a points file could not be told apart; ``header`` holds the first row of the file."""

    def __init__(self, message: str, path=None, header=None):
        super().__init__(message)
        self.path = path
        self.header = list(header or [])


def _norm(s: str) -> str:
    s = re.sub(r"[^a-z0-9_]", "", re.sub(r"[\s\-./]+", "_", s.strip().lower()))
    return _UNIT.sub("", s.strip("_"))


def _col(header, *names):
    h = [_norm(c) for c in header]
    for n in names:
        if n in h:
            return h.index(n)
    return None


def _to_float(s: str) -> float:
    s = s.strip()
    try:
        return float(s)
    except ValueError:
        return float(s.replace(",", "."))  # decimal comma in a semicolon or tab separated file


def _num(row, i, default):
    if i is None or i >= len(row) or not row[i].strip():
        return default
    return _to_float(row[i])


def _is_number(s: str) -> bool:
    try:
        _to_float(s)
        return True
    except ValueError:
        return False


def _read_text(path) -> str:
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-16"):
        try:
            text = raw.decode(enc)
        except UnicodeDecodeError:
            continue
        if enc == "utf-16" and not raw.startswith((b"\xff\xfe", b"\xfe\xff")):
            continue
        return text
    # an 8-bit Windows file: the letters ğ, ı, ş and their capitals sit where cp1252 has rare ones
    enc = "cp1254" if any(b in raw for b in (b"\xd0", b"\xdd", b"\xde", b"\xf0", b"\xfd", b"\xfe")) else "cp1252"
    return raw.decode(enc, errors="replace")


_EPSG_IN_NAME = re.compile(r"(?i)(?<![a-z])epsg[\s_:\-]*(\d{4,6})(?!\d)")


def crs_from_name(path) -> str | None:
    """A CRS named in a file name, such as ``points_EPSG4326.csv`` or ``gcp-epsg_32635.txt``.

    Only a code that pyproj knows is returned.
    """
    m = _EPSG_IN_NAME.search(Path(str(path)).name)
    if not m:
        return None
    code = f"EPSG:{m.group(1)}"
    try:
        from pyproj import CRS

        CRS.from_user_input(code)
    except Exception:  # noqa: BLE001 - pyproj missing or an unknown code
        return None
    return code


def accepted_names() -> str:
    """The header words a points file may use, for messages."""
    labels = {"name": "point name", "x": "X / easting", "y": "Y / northing", "z": "Z / height",
              "lon": "longitude", "lat": "latitude"}
    return "; ".join(f"{labels[k]}: {', '.join(POINT_ALIASES[k][:6])}" for k in labels)


def guess_columns(header) -> list[str]:
    """The field of each column in ``header`` (see :data:`POINT_FIELDS`), ``""`` where none fits."""
    norm = [_norm(c) for c in header]
    out = [""] * len(header)
    for field in POINT_FIELDS:
        for alias in POINT_ALIASES[field]:
            if alias in norm and not out[norm.index(alias)]:
                out[norm.index(alias)] = field
                break
    return out


def preview(path, rows: int = 8) -> list[list[str]]:
    """The first ``rows`` rows of a points file split into cells, for a column picker."""
    return _sniff_rows(_read_text(path))[:rows]


def _has_header(first: list[str], columns: list[str] | None) -> bool:
    if columns is not None:
        coord = [i for i, f in enumerate(columns) if f in ("x", "y", "z", "lon", "lat") and i < len(first)]
        return any(not _is_number(first[i]) for i in coord)
    if len(first) > 1:
        return not all(_is_number(c) for c in first[1:4] if c.strip())
    return True


def _plain_columns(width: int) -> list[str]:
    """Fields of a file without a header: name, x, y, z [, role], or x, y, z when the first cell is a number."""
    if width == 3:
        return ["x", "y", "z"]
    return ["name", "x", "y", "z", "role"][:width] + [""] * max(0, width - 5)


def _geographic(crs) -> bool | None:
    if not crs:
        return None
    try:
        from topolux.georef.crs import is_geographic

        return is_geographic(crs)
    except Exception:  # noqa: BLE001 - unknown system: no check
        return None


def read_points_csv(path, columns: list[str] | None = None, crs: str | None = None,
                    info: dict | None = None) -> dict[str, ControlPoint]:
    """Read a points file.

    The columns are found from the header words in :data:`POINT_ALIASES` (in
    any case, with or without units), or taken from ``columns``: the field of
    each column in file order (see :data:`POINT_FIELDS`, ``""`` to leave one
    out). A file without a header holds ``name, x, y, z [, role]``. Commas,
    semicolons, tabs and spaces all separate columns.

    Geographic coordinates are returned as ``(lat, lon, h)``, as everywhere in
    Topolux. Columns named longitude and latitude that hold projected values
    (beyond +-180 degrees) are read as easting and northing, with a warning.
    ``info`` (when given) gets ``"geographic"``: whether the values are
    latitudes and longitudes, and ``"warnings"``.
    """
    rows = _sniff_rows(_read_text(path))
    if not rows:
        raise ValueError(f"{path}: the file is empty")
    first = rows[0]
    if columns is not None:
        fields = [c or "" for c in columns]
        bad = sorted({f for f in fields if f not in POINT_FIELDS and f})
        if bad:
            raise ValueError(f"{path}: unknown column fields {bad}; use {', '.join(POINT_FIELDS)}")
    header = _has_header(first, columns)
    data = rows[1:] if header else rows
    if columns is None:
        fields = guess_columns(first) if header else _plain_columns(len(first))
    idx = {f: fields.index(f) for f in POINT_FIELDS if f in fields}
    warnings: list[str] = []
    geo_cols = "lat" in idx and "lon" in idx
    xy_cols = "x" in idx and "y" in idx
    if "z" not in idx or not (geo_cols or xy_cols):
        found = ", ".join(c for c in first) if header else f"{len(first)} columns without a header"
        raise ColumnsError(
            f"{path}: cannot tell which columns hold the point names and coordinates. Columns found: {found}. "
            f"Accepted header words, in any case: {accepted_names()}. Rename the header, or choose the columns "
            f"(the Control page asks for them; in topolux.toml set [control] columns, e.g. "
            f'columns = ["name", "x", "y", "z"]).', path, first)
    want_geo = _geographic(crs)
    use_geo = geo_cols and (not xy_cols or want_geo)
    if use_geo:
        i0, i1 = idx["lat"], idx["lon"]
    else:
        i0, i1 = idx["x"], idx["y"]
    iz, iname, irole = idx["z"], idx.get("name"), idx.get("role")
    isx, isy, isz = idx.get("sx"), idx.get("sy"), idx.get("sz")
    pts: dict[str, ControlPoint] = {}
    xyz_all, names, rest = [], [], []
    for k, r in enumerate(data, 1):
        if not any(c.strip() for c in r):
            continue
        name = (r[iname].strip() if iname is not None and iname < len(r) else "") or str(k)
        if name in names:
            raise ValueError(f"{path}: point {name} is listed twice")
        try:
            xyz = [_num(r, i, float("nan")) for i in (i0, i1, iz)]
            sx = _num(r, isx, 0.02)
            sy = _num(r, isy, sx)
            sz = _num(r, isz, 1.5 * sx)
        except ValueError as exc:
            raise ValueError(f"{path}: row {k + int(header)} ({', '.join(r)}): {exc}") from None
        role = _ROLE_WORDS.get(r[irole].strip().lower(), "gcp") if irole is not None and irole < len(r) else "gcp"
        names.append(name)
        xyz_all.append(xyz)
        rest.append(((sx, sy, sz), role))
    a = np.array(xyz_all, float).reshape(-1, 3)
    ok = np.isfinite(a[:, :2]).all(1)
    degrees = bool(ok.any()) and bool(np.all(np.abs(a[ok, 0]) <= 180) and np.all(np.abs(a[ok, 1]) <= 180))
    geographic = False
    if use_geo:
        lat_range = bool(np.all(np.abs(a[ok, 0]) <= 90)) if ok.any() else True
        if degrees and lat_range:
            geographic = True
        elif degrees:
            raise ValueError(f"{path}: the latitude column holds values beyond 90 degrees; check the columns")
        else:
            # named latitude and longitude, but the values are projected: longitude is the easting
            a[:, [0, 1]] = a[:, [1, 0]]
            warnings.append(f"{Path(path).name}: the columns {first[idx['lon']]!r} and {first[idx['lat']]!r} "
                            "hold projected coordinates, not degrees; read as easting and northing")
    elif want_geo:
        geographic = True
        if degrees and ok.any() and np.any(np.abs(a[ok, 0]) > 90) and np.all(np.abs(a[ok, 1]) <= 90):
            a[:, [0, 1]] = a[:, [1, 0]]  # x, y in a geographic system: longitude, latitude
        elif not degrees:
            raise ValueError(f"{path}: the coordinates are projected (beyond 180 degrees) but the system of the "
                             f"points, {crs}, is geographic; set the system of the control points")
    for w in warnings:
        log.warning("%s", w)
    for name, xyz, (sig, role) in zip(names, a, rest):
        pts[name] = ControlPoint(name, xyz, sig, role)
    if info is not None:
        info["geographic"] = geographic
        info["warnings"] = warnings
        info["fields"] = fields
    return pts


def read_observations_csv(path) -> list[ControlObservation]:
    rows = _sniff_rows(_read_text(path))
    if not rows:
        return []
    header = rows[0]
    if _is_number(header[-1]):
        data, ip, ii, iu, iv = rows, 0, 1, 2, 3
    else:
        data = rows[1:]
        ip = _col(header, "point", "name", "gcp", "id", "label", "point_name", "pointname", "target")
        ii = _col(header, "image", "image_name", "imagename", "photo", "photo_name", "file", "filename")
        iu = _col(header, "u", "x", "col", "column", "px", "pixel_x", "image_x")
        iv = _col(header, "v", "y", "row", "py", "pixel_y", "image_y")
        if None in (ip, ii, iu, iv):
            raise ValueError(f"{path}: need point, image, u, v columns (pixel position from the top-left "
                             f"corner); columns found: {', '.join(header)}")
    out = []
    for k, r in enumerate(data, 1):
        if not any(c.strip() for c in r):
            continue
        try:
            out.append(ControlObservation(r[ip], r[ii], (_to_float(r[iu]), _to_float(r[iv]))))
        except (IndexError, ValueError) as exc:
            raise ValueError(f"{path}: row {k} ({', '.join(r)}): {exc}") from None
    return out


@CONTROL_READERS.register("csv")
def read_control_csv(points, observations=None, crs=None, columns=None) -> ControlSet:
    info: dict = {}
    pts = read_points_csv(points, columns, crs, info)
    obs = read_observations_csv(observations) if observations else []
    if info.get("geographic") and (crs is None or _geographic(crs) is False):
        log.warning("%s holds latitudes and longitudes; reading the points as WGS 84 (EPSG:4326)",
                    Path(points).name)
        crs = "EPSG:4326"
    return ControlSet(crs, pts, obs)


@CONTROL_READERS.register("gcp_list")
def read_gcp_list(points, observations=None, crs=None, columns=None) -> ControlSet:
    lines = [ln.strip() for ln in Path(points).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    header_crs = lines[0]
    if header_crs.upper().startswith("WGS84 UTM"):
        zone = header_crs.split()[-1]
        num, hemi = int(zone[:-1]), zone[-1].upper()
        header_crs = f"EPSG:{(32600 if hemi == 'N' else 32700) + num}"
    elif header_crs.startswith("+proj") or header_crs.upper().startswith("EPSG:"):
        pass
    else:
        raise ValueError(f"{points}: first line must be the CRS")
    pts: dict[str, ControlPoint] = {}
    obs = []
    key_to_name: dict[tuple, str] = {}
    for ln in lines[1:]:
        p = ln.split()
        x, y, z, u, v = (float(c) for c in p[:5])
        image = p[5]
        name = p[6] if len(p) > 6 else None
        key = (round(x, 4), round(y, 4), round(z, 4))
        if name is None:
            name = key_to_name.setdefault(key, f"gcp{len(key_to_name) + 1}")
        if name not in pts:
            pts[name] = ControlPoint(name, np.array([x, y, z]))
        obs.append(ControlObservation(name, image, (u, v)))
    return ControlSet(crs or header_crs, pts, obs)


def read_control(points, observations=None, fmt: str = "auto", crs=None, columns=None) -> ControlSet:
    """Read control points (and their image measurements); ``columns`` names the field of each column
    of a CSV points file whose header Topolux cannot read (see :func:`read_points_csv`)."""
    if fmt == "auto":
        lines = _read_text(points).lstrip().splitlines()
        first = lines[0] if lines else ""
        fmt = "gcp_list" if ("," not in first and (first.startswith("+proj") or first.upper().startswith(
            ("EPSG:", "WGS84")))) else "csv"
    extra = {"columns": list(columns)} if columns else {}
    return CONTROL_READERS.get(fmt)(points, observations, crs=crs, **extra)


def read_project_control(cfg) -> ControlSet:
    """The control points of a project, read with its ``[control]`` settings."""
    c = cfg.control
    used = c.crs or cfg.crs.target
    named = crs_from_name(c.file) if c.file else None
    if named and used and named != used:
        log.warning("the name of the control points file says %s, but the points are read as %s; set control.crs "
                    "if the file name is right", named, used)
    return read_control(cfg.resolve(c.file), cfg.resolve(c.observations), c.format, used, c.columns)


def check_project_control(cfg) -> list[str]:
    """Problems with the control files of a project, found before any processing; empty when they read."""
    c = cfg.control
    if c.file is None:
        return []
    problems = []
    for label, f in (("control points file", c.file), ("control measurements file", c.observations)):
        if f is not None and not cfg.resolve(f).is_file():
            problems.append(f"the {label} {cfg.resolve(f)} does not exist")
    if problems:
        return problems
    try:
        cs = read_project_control(cfg)
    except Exception as exc:  # noqa: BLE001 - reported before the run starts
        return [str(exc)]
    if not cs.points:
        return [f"no control points in {cfg.resolve(c.file)}"]
    return []

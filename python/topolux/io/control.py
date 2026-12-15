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

from pathlib import Path

import numpy as np

from topolux.core.model import ControlObservation, ControlPoint, ControlSet
from topolux.core.registry import CONTROL_READERS
from topolux.io.positions import _sniff_rows

_ROLE_WORDS = {"gcp": "gcp", "control": "gcp", "cp": "cp", "check": "cp", "checkpoint": "cp", "chk": "cp",
               "mtp": "mtp", "tie": "mtp", "tiepoint": "mtp", "manual": "mtp"}


def _col(header, *names):
    h = [c.strip().lower() for c in header]
    for n in names:
        if n in h:
            return h.index(n)
    return None


def _num(row, i, default):
    if i is None or i >= len(row) or not row[i].strip():
        return default
    return float(row[i])


def read_points_csv(path) -> dict[str, ControlPoint]:
    rows = _sniff_rows(Path(path).read_text(encoding="utf-8-sig"))
    header = rows[0]
    has_header = not _is_number(header[1]) if len(header) > 1 else True
    if has_header:
        data = rows[1:]
        i_name = _col(header, "name", "id", "point", "label")
        ix, iy, iz = _col(header, "x", "e", "easting", "lon"), _col(header, "y", "n", "northing", "lat"), _col(
            header, "z", "h", "height", "elevation")
        isx, isy, isz = _col(header, "sx", "std_x", "sigma_x"), _col(header, "sy", "std_y", "sigma_y"), _col(
            header, "sz", "std_z", "sigma_z")
        irole = _col(header, "role", "type", "kind")
    else:
        data = rows
        i_name, ix, iy, iz, isx, isy, isz = 0, 1, 2, 3, None, None, None
        irole = 4 if len(rows[0]) > 4 else None
    if None in (i_name, ix, iy, iz):
        raise ValueError(f"{path}: need name, x, y, z columns")
    pts = {}
    for r in data:
        sx = _num(r, isx, 0.02)
        sy = _num(r, isy, sx)
        sz = _num(r, isz, 1.5 * sx)
        role = _ROLE_WORDS.get(r[irole].strip().lower(), "gcp") if irole is not None and irole < len(r) else "gcp"
        xyz = [_num(r, i, float("nan")) for i in (ix, iy, iz)]
        pts[r[i_name]] = ControlPoint(r[i_name], xyz, (sx, sy, sz), role)
    return pts


def read_observations_csv(path) -> list[ControlObservation]:
    rows = _sniff_rows(Path(path).read_text(encoding="utf-8-sig"))
    header = rows[0]
    if _is_number(header[-1]):
        data, ip, ii, iu, iv = rows, 0, 1, 2, 3
    else:
        data = rows[1:]
        ip = _col(header, "point", "name", "gcp", "id")
        ii = _col(header, "image", "image_name", "file", "filename")
        iu = _col(header, "u", "x", "col", "px")
        iv = _col(header, "v", "y", "row", "py")
        if None in (ip, ii, iu, iv):
            raise ValueError(f"{path}: need point, image, u, v columns")
    return [ControlObservation(r[ip], r[ii], (float(r[iu]), float(r[iv]))) for r in data]


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


@CONTROL_READERS.register("csv")
def read_control_csv(points, observations=None, crs=None) -> ControlSet:
    pts = read_points_csv(points)
    obs = read_observations_csv(observations) if observations else []
    return ControlSet(crs, pts, obs)


@CONTROL_READERS.register("gcp_list")
def read_gcp_list(points, observations=None, crs=None) -> ControlSet:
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


def read_control(points, observations=None, fmt: str = "auto", crs=None) -> ControlSet:
    if fmt == "auto":
        first = Path(points).read_text(errors="ignore").lstrip().splitlines()[0]
        fmt = "gcp_list" if ("," not in first and (first.startswith("+proj") or first.upper().startswith(
            ("EPSG:", "WGS84")))) else "csv"
    return CONTROL_READERS.get(fmt)(points, observations, crs=crs)

"""Readers for camera position files.

A reader returns either a :class:`PositionTable` (one position per image
name) or a :class:`~topolux.gnss.trajectory.Trajectory` (positions over
time, matched to images by their capture time). Readers are plugins in the
``topolux.position_readers`` registry.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from topolux.core.registry import POSITION_READERS
from topolux.gnss.trajectory import GPS_UTC_LEAP_S, Trajectory, gps_week_tow_to_unix


@dataclass
class PositionTable:
    """Positions keyed by image name, coordinates in ``crs``."""

    names: list[str]
    coords: np.ndarray
    crs: str = "EPSG:4979"
    sigma: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def lookup(self) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
        return {
            n: (self.coords[i], None if self.sigma is None else self.sigma[i]) for i, n in enumerate(self.names)
        }


_ALIASES = {
    "name": ("image", "name", "filename", "file", "image_name", "label", "photo"),
    "time": ("time", "timestamp", "utc", "unix", "t"),
    "lat": ("lat", "latitude", "phi"),
    "lon": ("lon", "long", "longitude", "lambda"),
    "h": ("h", "height", "ellh", "alt", "altitude", "elevation"),
    "x": ("x", "easting", "e"),
    "y": ("y", "northing", "n"),
    "z": ("z", "up", "u"),
    "se": ("sx", "std_e", "sde", "sigma_e", "std_x", "sigma_x", "sigma_h", "std_h"),
    "sn": ("sy", "std_n", "sdn", "sigma_n", "std_y", "sigma_y"),
    "su": ("sz", "std_u", "sdu", "sigma_u", "std_z", "sigma_z", "sigma_v", "std_v"),
}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9_]", "", s.strip().lower().replace(" ", "_"))


def _find(header: list[str], key: str) -> int | None:
    names = [_norm(h) for h in header]
    for alias in _ALIASES[key]:
        if alias in names:
            return names.index(alias)
    return None


def _sniff_rows(text: str) -> list[list[str]]:
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    sample = "\n".join(lines[:20])
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t ")
        delim = dialect.delimiter
    except csv.Error:
        delim = ","
    if delim == " ":
        return [ln.split() for ln in lines]
    return [[c.strip() for c in row] for row in csv.reader(io.StringIO("\n".join(lines)), delimiter=delim)]


def _parse_time_cell(s: str) -> float:
    try:
        return float(s)
    except ValueError:
        pass
    s = s.strip().replace("T", " ").rstrip("Z")
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
    raise ValueError(f"cannot parse time {s!r}")


@POSITION_READERS.register("csv")
def read_csv(path, crs: str = "EPSG:4979"):
    """CSV with a header row.

    Columns (case-insensitive, common aliases accepted): ``image`` or
    ``time``; ``lat, lon, h`` for geographic or ``x, y, z`` for projected
    coordinates; optional ``sx, sy, sz`` 1-sigma in meters.
    """
    rows = _sniff_rows(Path(path).read_text(encoding="utf-8-sig"))
    if len(rows) < 2:
        raise ValueError(f"{path}: no data rows")
    header, data = rows[0], rows[1:]
    i_name, i_time = _find(header, "name"), _find(header, "time")
    geo = [_find(header, k) for k in ("lat", "lon", "h")]
    prj = [_find(header, k) for k in ("x", "y", "z")]
    if prj[2] is None:
        prj[2] = geo[2]  # "height" column next to easting/northing
    cols = geo if None not in geo else prj
    if None in cols:
        raise ValueError(f"{path}: need lat/lon/h or x/y/z columns, header is {header}")
    sig_cols = [_find(header, k) for k in ("se", "sn", "su")]
    coords = np.array([[float(r[c]) for c in cols] for r in data])
    sigma = None
    if sig_cols[0] is not None:
        se = np.array([float(r[sig_cols[0]]) for r in data])
        sn = np.array([float(r[sig_cols[1]]) for r in data]) if sig_cols[1] is not None else se
        su = np.array([float(r[sig_cols[2]]) for r in data]) if sig_cols[2] is not None else 2 * se
        sigma = np.stack([se, sn, su], axis=1)
    if i_name is not None:
        return PositionTable([r[i_name] for r in data], coords, crs, sigma)
    if i_time is not None:
        times = np.array([_parse_time_cell(r[i_time]) for r in data])
        return Trajectory(times, coords, crs, sigma)
    raise ValueError(f"{path}: need an image name column or a time column")


@POSITION_READERS.register("pos")
def read_rtklib_pos(path, crs: str = "EPSG:4979"):
    """RTKLIB ``.pos`` solution file with lat/lon/height output.

    Times in GPST are converted to UTC. The ``crs`` argument is ignored;
    the file header decides (geodetic coordinates on the solution datum).
    """
    times, coords, q, sig = [], [], [], []
    gpst = True
    for line in Path(path).read_text(errors="ignore").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("%"):
            if "UTC" in s and "GPST" not in s:
                gpst = False
            continue
        parts = s.split()
        if "/" in parts[0]:  # yyyy/mm/dd hh:mm:ss.sss
            t = datetime.strptime(parts[0] + " " + parts[1][:15], "%Y/%m/%d %H:%M:%S.%f" if "." in parts[1]
                                  else "%Y/%m/%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
            if gpst:
                t -= GPS_UTC_LEAP_S
            rest = parts[2:]
        else:  # week tow
            t = float(gps_week_tow_to_unix(float(parts[0]), float(parts[1]), to_utc=gpst))
            rest = parts[2:]
        lat, lon, h = float(rest[0]), float(rest[1]), float(rest[2])
        times.append(t)
        coords.append((lat, lon, h))
        q.append(int(rest[3]) if len(rest) > 3 else 0)
        if len(rest) > 7:
            sdn, sde, sdu = float(rest[5]), float(rest[6]), float(rest[7])
            sig.append((sde, sdn, sdu))
    if not times:
        raise ValueError(f"{path}: no solution epochs")
    sigma = np.array(sig) if len(sig) == len(times) else None
    return Trajectory(np.array(times), np.array(coords), "EPSG:4979", sigma, np.array(q))


def read_positions(path, fmt: str = "auto", crs: str = "EPSG:4979"):
    path = Path(path)
    if fmt == "auto":
        fmt = "pos" if path.suffix.lower() == ".pos" else "csv"
    return POSITION_READERS.get(fmt)(path, crs=crs)

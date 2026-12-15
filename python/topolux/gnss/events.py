"""Camera exposure events and camera positions from a GNSS trajectory.

DJI aircraft with an RTK module write a ``*_Timestamp.MRK`` file next to the
photos of each flight. Every line is one exposure::

    1  287935.418918 [2134]  -14,N  10,E  184,V  22.579,Lat  113.938,Lon  32.874,Ellh  0.013, 0.012, 0.032  50,Q

that is the photo number, GPS seconds of week, GPS week, the offset from
the antenna phase centre to the camera centre in mm (north, east, and
vertical with down positive), the real-time position of the antenna,
its standard deviations (north, east, up, m) and the solution flag
(50 fixed, 34 float, 16 single, 0 none).

With a post-processed trajectory the antenna position is interpolated at
each exposure time; the offset then moves it to the camera centre.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from topolux.georef.crs import ecef_to_geodetic, enu_rotation, geodetic_to_ecef
from topolux.gnss.trajectory import GPS_UTC_LEAP_S, Trajectory, gps_week_tow_to_unix

_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
_PHOTO = re.compile(r"(\d{3,5})(?:_[A-Za-z]{1,3})?$")
DJI_QUALITY = {50: 1, 34: 2, 16: 5, 0: 0}  # MRK flag -> RTKLIB quality


@dataclass
class ExposureEvents:
    """Exposures of one camera: numbers, UTC times and antenna-to-camera offsets."""

    numbers: np.ndarray
    times: np.ndarray  # UTC unix seconds
    offset_enu: np.ndarray  # (N, 3) m, antenna -> camera centre in east, north, up
    antenna: np.ndarray | None = None  # (N, 3) lat, lon, h of the real-time antenna position
    sigma: np.ndarray | None = None  # (N, 3) east, north, up
    quality: np.ndarray | None = None
    source: str = ""
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.numbers)


def read_mrk(path, week: int | None = None, time_system: str = "gpst") -> ExposureEvents:
    """Read a DJI ``Timestamp.MRK`` file; ``week`` is needed only when lines carry none."""
    nums, times, off, ant, sig, q = [], [], [], [], [], []
    for line in Path(path).read_text(errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        has_week = "[" in line
        v = [float(x) for x in _NUMBER.findall(line)]
        need = 13 if has_week else 12
        if len(v) < need:
            continue
        if not has_week:
            if week is None:
                raise ValueError(f"{path}: lines carry no GPS week; set gnss.events_week")
            v.insert(2, float(week))
        n, tow, wk, dn, de, dv, lat, lon, h, sn, se, su, flag = v[:13]
        nums.append(int(n))
        times.append(float(gps_week_tow_to_unix(wk, tow, to_utc=False)))
        off.append((de / 1000.0, dn / 1000.0, -dv / 1000.0))
        ant.append((lat, lon, h))
        sig.append((se, sn, su))
        q.append(DJI_QUALITY.get(int(flag), 0))
    if not nums:
        raise ValueError(f"{path}: no exposure lines")
    t = np.array(times)
    if time_system == "gpst":
        t = t - GPS_UTC_LEAP_S
    return ExposureEvents(np.array(nums), t, np.array(off), np.array(ant), np.array(sig), np.array(q),
                          source=str(path))


def photo_number(name: str) -> int | None:
    """Exposure number in a DJI file name, e.g. ``DJI_20240101120000_0042_D.JPG`` -> 42."""
    stem = Path(name).stem
    m = _PHOTO.search(stem)
    return int(m.group(1)) if m else None


def apply_offsets(llh: np.ndarray, offset_enu: np.ndarray) -> np.ndarray:
    """Move geodetic points (lat, lon, h) by local east/north/up offsets in metres."""
    llh = np.atleast_2d(np.asarray(llh, float))
    out = np.empty_like(llh)
    ecef = geodetic_to_ecef(llh[:, 0], llh[:, 1], llh[:, 2])
    for i in range(len(llh)):
        r = enu_rotation(llh[i, 0], llh[i, 1])  # rows: east, north, up in ECEF
        out[i] = ecef[i] + r.T @ offset_enu[i]
    return ecef_to_geodetic(out)


def camera_positions(events: ExposureEvents, trajectory: Trajectory | None = None,
                     max_gap_s: float = 1.0, apply_offset: bool = True,
                     sigma_floor: tuple[float, float, float] = (0.0, 0.0, 0.0)):
    """Camera centres (lat, lon, h), 1-sigma (E, N, U) and an ok mask for each event.

    Without a trajectory the real-time antenna positions of the events are used.
    """
    if trajectory is not None:
        if trajectory.crs != "EPSG:4979":
            raise ValueError("the trajectory must be geodetic (EPSG:4979)")
        llh, sig, ok = trajectory.interpolate(events.times, max_gap_s)
        if sig is None:
            sig = np.full((len(events), 3), np.nan)
    else:
        if events.antenna is None:
            raise ValueError("events carry no positions and no trajectory was given")
        llh = events.antenna.copy()
        sig = events.sigma.copy() if events.sigma is not None else np.full((len(events), 3), np.nan)
        ok = np.all(np.isfinite(llh), axis=1)
        if events.quality is not None:
            ok &= events.quality > 0
    if apply_offset and ok.any():
        llh[ok] = apply_offsets(llh[ok], events.offset_enu[ok])
    sig = np.maximum(sig, np.asarray(sigma_floor, float))
    return llh, sig, ok


def assign_images(events: ExposureEvents, image_names: list[str], folders: dict | None = None) -> dict[str, int]:
    """Map image names to event indices by the exposure number in each name.

    Images in the folder of the MRK file are preferred, so several flights
    with restarting photo numbers can share one project. ``folders`` gives the
    folder each photo is in (by name); without it the folder in the name counts.
    """
    folder = Path(events.source).parent.name if events.source else ""
    if folders and events.source:
        home = Path(events.source).resolve().parent
        same_dir = {n for n, d in folders.items() if Path(d).resolve() == home}
    else:
        same_dir = None
    by_number = {int(n): i for i, n in enumerate(events.numbers)}
    out: dict[str, int] = {}
    groups: dict[int, list[str]] = {}
    for name in image_names:
        n = photo_number(name)
        if n is not None and n in by_number:
            groups.setdefault(n, []).append(name)
    for n, names in groups.items():
        if len(names) > 1 and same_dir is not None:
            names = [x for x in names if x in same_dir] or names
        if len(names) > 1 and folder:
            same = [x for x in names if Path(x).parent.name == folder]
            names = same or names
        if len(names) == 1:
            out[names[0]] = by_number[n]
    return out

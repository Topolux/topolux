"""Coordinate reference systems.

PROJ (through pyproj) does all CRS work when it is installed, including
datum and epoch handling. Without pyproj, only geodetic WGS84 input and a
local east-north-up output frame are available.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

WGS84_A = 6378137.0
WGS84_F = 1 / 298.257223563
WGS84_E2 = WGS84_F * (2 - WGS84_F)

LOCAL_ENU_PREFIX = "LOCAL_ENU:"

try:  # pragma: no cover - depends on the environment
    import pyproj

    HAVE_PYPROJ = True
except ImportError:  # pragma: no cover
    pyproj = None
    HAVE_PYPROJ = False


def geodetic_to_ecef(lat, lon, h) -> np.ndarray:
    lat, lon, h = (np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float)), np.asarray(h, float))
    n = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
    x = (n + h) * np.cos(lat) * np.cos(lon)
    y = (n + h) * np.cos(lat) * np.sin(lon)
    z = (n * (1 - WGS84_E2) + h) * np.sin(lat)
    return np.stack([x, y, z], axis=-1)


def ecef_to_geodetic(xyz) -> np.ndarray:
    """Bowring's method, iterated; returns (lat, lon, h) in degrees and meters."""
    xyz = np.atleast_2d(np.asarray(xyz, float))
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1 - WGS84_E2))
    for _ in range(6):
        n = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - n
        lat = np.arctan2(z, p * (1 - WGS84_E2 * n / (n + h)))
    n = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
    h = p / np.cos(lat) - n
    return np.stack([np.degrees(lat), np.degrees(lon), h], axis=-1)


def enu_rotation(lat0: float, lon0: float) -> np.ndarray:
    """Rotation matrix from ECEF deltas to local east, north, up."""
    la, lo = math.radians(lat0), math.radians(lon0)
    return np.array(
        [
            [-math.sin(lo), math.cos(lo), 0.0],
            [-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)],
            [math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)],
        ]
    )


def utm_epsg(lat: float, lon: float) -> int:
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def local_enu_crs(lat0: float, lon0: float, h0: float) -> str:
    return f"{LOCAL_ENU_PREFIX}{lat0:.9f},{lon0:.9f},{h0:.4f}"


def parse_local_enu(crs: str) -> tuple[float, float, float] | None:
    if not crs or not crs.startswith(LOCAL_ENU_PREFIX):
        return None
    lat, lon, h = (float(v) for v in crs[len(LOCAL_ENU_PREFIX):].split(","))
    return lat, lon, h


def is_geographic(crs: str) -> bool:
    if crs.upper() in ("EPSG:4326", "EPSG:4979", "WGS84", "EPSG:4937", "EPSG:4258"):
        return True
    if HAVE_PYPROJ and parse_local_enu(crs) is None:
        return pyproj.CRS.from_user_input(crs).is_geographic
    return False


def epsg_code(crs: str | None) -> int | None:
    if not crs or parse_local_enu(crs):
        return None
    if crs.upper().startswith("EPSG:"):
        try:
            return int(crs.split(":")[1].split("+")[0])
        except ValueError:
            pass
    if HAVE_PYPROJ:
        try:
            return pyproj.CRS.from_user_input(crs).to_epsg()
        except pyproj.exceptions.CRSError:
            return None
    return None


def crs_wkt(crs: str | None) -> str | None:
    if not crs or not HAVE_PYPROJ or parse_local_enu(crs):
        return None
    return pyproj.CRS.from_user_input(crs).to_wkt()


@lru_cache(maxsize=32)
def _transformer(src: str, dst: str):
    return pyproj.Transformer.from_crs(src, dst, always_xy=True)


def transform(coords, src: str, dst: str) -> np.ndarray:
    """Transform (N, 3) coordinates between CRSs.

    Geographic coordinates are (lat, lon, h) in degrees, as in the rest of
    Topolux; projected ones are (x/easting, y/northing, z).
    """
    c = np.atleast_2d(np.asarray(coords, float))
    if src == dst:
        return c.copy()
    s_enu, d_enu = parse_local_enu(src), parse_local_enu(dst)
    if s_enu or d_enu:
        geo = c if not s_enu else _enu_to_geodetic(c, *s_enu)
        if not s_enu and not is_geographic(src):
            geo = transform(c, src, "EPSG:4979")
        if d_enu:
            return _geodetic_to_enu(geo, *d_enu)
        return transform(geo, "EPSG:4979", dst)
    if not HAVE_PYPROJ:
        raise RuntimeError(f"transforming {src} -> {dst} needs pyproj (pip install pyproj)")
    src_geo, dst_geo = is_geographic(src), is_geographic(dst)
    a, b = (c[:, 1], c[:, 0]) if src_geo else (c[:, 0], c[:, 1])
    x, y, z = _transformer(src, dst).transform(a, b, c[:, 2])
    x, y, z = np.asarray(x), np.asarray(y), np.asarray(z)
    return np.stack([y, x, z] if dst_geo else [x, y, z], axis=1)


def _geodetic_to_enu(llh, lat0, lon0, h0) -> np.ndarray:
    e = geodetic_to_ecef(llh[:, 0], llh[:, 1], llh[:, 2])
    e0 = geodetic_to_ecef(lat0, lon0, h0)
    return (e - e0) @ enu_rotation(lat0, lon0).T


def _enu_to_geodetic(enu, lat0, lon0, h0) -> np.ndarray:
    e0 = geodetic_to_ecef(lat0, lon0, h0)
    return ecef_to_geodetic(enu @ enu_rotation(lat0, lon0) + e0)


def choose_target_crs(target: str | None, lat0: float, lon0: float, h0: float = 0.0) -> str:
    """Target CRS from the config, else UTM (with pyproj) or local ENU."""
    if target:
        return target
    if HAVE_PYPROJ:
        return f"EPSG:{utm_epsg(lat0, lon0)}"
    return local_enu_crs(lat0, lon0, h0)

"""EXIF and XMP metadata of drone images.

Only the file header is read; pixels are not decoded. Many images are read
in parallel threads, since the work is file I/O.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image

EXIF_IFD = 0x8769
GPS_IFD = 0x8825

_XMP_ATTR = re.compile(rb'(?:drone-dji|Camera|drone):(\w+)="([^"]*)"')
_XMP_ELEM = re.compile(rb"<(?:drone-dji|Camera|drone):(\w+)>([^<]*)</")
_XMP_SCAN_BYTES = 256 * 1024


@dataclass
class ImageMeta:
    path: str
    width: int = 0
    height: int = 0
    make: str = ""
    model: str = ""
    focal_mm: float | None = None
    focal_35mm: float | None = None
    focal_px: float | None = None
    principal_point: tuple[float, float] | None = None
    timestamp: float | None = None  # seconds since 1970 (UTC when the offset is known)
    lat: float | None = None
    lon: float | None = None
    alt: float | None = None
    alt_ref: str = "unknown"  # "msl" for EXIF/DJI absolute altitude
    relative_alt: float | None = None  # height above the take-off point (DJI XMP), m
    gimbal: tuple[float, float, float] | None = None  # yaw, pitch, roll
    rtk_flag: int | None = None
    rtk_std: tuple[float, float, float] | None = None  # east, north, up (m)
    speed: tuple[float, float, float] | None = None  # flight velocity east, north, up (m/s), DJI XMP
    xmp: dict[str, str] = field(default_factory=dict)

    @property
    def has_gps(self) -> bool:
        return self.lat is not None and self.lon is not None


def _ratio(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _dms(v, ref) -> float | None:
    try:
        d, m, s = (float(x) for x in v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    val = d + m / 60.0 + s / 3600.0
    if isinstance(ref, bytes):
        ref = ref.decode(errors="ignore")
    return -val if str(ref).strip().upper() in ("S", "W") else val


def _parse_time(dt: str | None, subsec: str | None, offset: str | None) -> float | None:
    if not dt:
        return None
    try:
        t = datetime.strptime(dt.strip().rstrip("\x00"), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    tz = timezone.utc
    if offset:
        m = re.match(r"([+-])(\d{2}):?(\d{2})", offset.strip())
        if m:
            sign = 1 if m.group(1) == "+" else -1
            tz = timezone(sign * timedelta(hours=int(m.group(2)), minutes=int(m.group(3))))
    ts = t.replace(tzinfo=tz).timestamp()
    if subsec:
        digits = re.sub(r"\D", "", subsec)
        if digits:
            ts += float("0." + digits)
    return ts


def _scan_xmp(path: str) -> dict[str, str]:
    with open(path, "rb") as fh:
        head = fh.read(_XMP_SCAN_BYTES)
    start = head.find(b"<x:xmpmeta")
    if start < 0:
        return {}
    end = head.find(b"</x:xmpmeta>", start)
    block = head[start : end if end > 0 else len(head)]
    out = {}
    for rx in (_XMP_ATTR, _XMP_ELEM):
        for k, v in rx.findall(block):
            out.setdefault(k.decode(), v.decode(errors="ignore").strip())
    return out


def _f(d: dict, *keys) -> float | None:
    for k in keys:
        if k in d:
            try:
                return float(d[k])
            except ValueError:
                pass
    return None


def read_image_meta(path: str | Path) -> ImageMeta:
    path = str(path)
    meta = ImageMeta(path)
    from topolux.io import formats

    if Path(path).suffix.lower() in formats.HEIF_EXTENSIONS:
        formats.register()
    with Image.open(path) as img:
        meta.width, meta.height = img.size
        exif = img.getexif()
        ifd = exif.get_ifd(EXIF_IFD)
        gps = exif.get_ifd(GPS_IFD)
    meta.make = str(exif.get(271, "")).strip("\x00 ")
    meta.model = str(exif.get(272, "")).strip("\x00 ")
    meta.focal_mm = _ratio(ifd.get(37386))
    meta.focal_35mm = _ratio(ifd.get(41989)) or None
    fpx_res, fp_unit = _ratio(ifd.get(41486)), ifd.get(41488)
    if meta.focal_mm and fpx_res:
        per_mm = {2: 1 / 25.4, 3: 1 / 10.0, 4: 1.0}.get(int(fp_unit or 2), 1 / 25.4)
        meta.focal_px = meta.focal_mm * fpx_res * per_mm
    meta.timestamp = _parse_time(
        ifd.get(36867) or exif.get(306), ifd.get(37521), ifd.get(36881) or ifd.get(36880)
    )
    if gps:
        meta.lat = _dms(gps.get(2), gps.get(1, "N"))
        meta.lon = _dms(gps.get(4), gps.get(3, "E"))
        alt = _ratio(gps.get(6))
        if alt is not None:
            ref = gps.get(5, 0)
            if isinstance(ref, bytes):
                ref = ref[0] if ref else 0
            meta.alt = -alt if int(ref) == 1 else alt
            meta.alt_ref = "msl"

    xmp = _scan_xmp(path)
    meta.xmp = xmp
    if xmp:
        lat = _f(xmp, "GpsLatitude", "Latitude")
        lon = _f(xmp, "GpsLongitude", "GpsLongtitude", "Longitude")
        if lat is not None and lon is not None and (meta.lat is None or abs(lat) > 0):
            meta.lat, meta.lon = lat, lon
        alt = _f(xmp, "AbsoluteAltitude")
        if alt is not None:
            meta.alt, meta.alt_ref = alt, "msl"
        meta.relative_alt = _f(xmp, "RelativeAltitude")
        yaw = _f(xmp, "GimbalYawDegree")
        pitch = _f(xmp, "GimbalPitchDegree")
        roll = _f(xmp, "GimbalRollDegree")
        if yaw is not None and pitch is not None:
            meta.gimbal = (yaw, pitch, roll or 0.0)
        flag = _f(xmp, "RtkFlag")
        if flag is not None:
            meta.rtk_flag = int(flag)
        stds = (_f(xmp, "RtkStdLon"), _f(xmp, "RtkStdLat"), _f(xmp, "RtkStdHgt"))
        if all(s is not None for s in stds):
            meta.rtk_std = stds  # type: ignore[assignment]
        # DJI flight velocity: X north, Y east, Z down (m/s)
        vn, ve, vd = _f(xmp, "FlightXSpeed"), _f(xmp, "FlightYSpeed"), _f(xmp, "FlightZSpeed")
        if vn is not None and ve is not None:
            meta.speed = (ve, vn, -(vd or 0.0))
        fpx = _f(xmp, "CalibratedFocalLength")
        if fpx:
            meta.focal_px = fpx
        cx, cy = _f(xmp, "CalibratedOpticalCenterX"), _f(xmp, "CalibratedOpticalCenterY")
        if cx is not None and cy is not None:
            meta.principal_point = (cx, cy)
    return meta


def read_many(paths, threads: int = 8) -> list[ImageMeta]:
    paths = [str(p) for p in paths]
    if threads <= 1 or len(paths) < 4:
        return [read_image_meta(p) for p in paths]
    with ThreadPoolExecutor(max_workers=min(threads, 32)) as ex:
        return list(ex.map(read_image_meta, paths))


def initial_focal_px(meta: ImageMeta) -> tuple[float, str]:
    """Best focal length guess in pixels and where it came from."""
    longest = max(meta.width, meta.height)
    if meta.focal_px:
        return meta.focal_px, "exif"
    if meta.focal_35mm:
        return meta.focal_35mm / 36.0 * longest, "exif35"
    return 1.2 * longest, "default"


def prior_sigma(meta: ImageMeta) -> tuple[float, float, float]:
    """1-sigma (east, north, up) of the image position from its metadata."""
    if meta.rtk_flag is not None and meta.rtk_flag >= 50:  # DJI: 50 = fixed solution
        if meta.rtk_std:
            return tuple(max(s, 0.01) for s in meta.rtk_std)  # type: ignore[return-value]
        return (0.03, 0.03, 0.05)
    if meta.rtk_flag is not None and meta.rtk_flag >= 34:  # float solution
        return (0.5, 0.5, 1.0)
    return (5.0, 5.0, 10.0)

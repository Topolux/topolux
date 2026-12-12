"""Radiometric calibration: raw digital numbers to radiance-like values and reflectance.

For each band image::

    value = c_vig(x, y) * c_row(y) * a1 * p_cam * (DN - black) / 2**bits / (gain * exposure)
    reflectance = k_band * value / irradiance

``c_vig`` is the lens vignetting correction (MicaSense ``VignettingPolynomial``
or DJI ``VignettingData``), ``c_row`` and ``a1`` the MicaSense
``RadiometricCalibration`` terms, ``p_cam`` DJI's ``SensorGainAdjustment``,
and ``irradiance`` the reading of the sunlight sensor at the exposure (1 when
it is missing or not used). ``k_band`` comes from images of a calibration
panel with known reflectance; without a panel it is pi, which is right for
cameras that report radiance and irradiance in the same units (MicaSense)
and approximate for others.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from topolux.msi.bands import xmp_get


def _floats(v) -> list[float]:
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        items = v
    else:
        items = str(v).replace(",", " ").split()
    out = []
    for x in items:
        try:
            out.append(float(x))
        except ValueError:
            pass
    return out


def _float(v, default=None):
    f = _floats(v)
    return f[0] if f else default


@dataclass
class BandCalibration:
    black: float = 0.0
    bits: int = 16
    exposure_s: float = 1.0
    gain: float = 1.0
    a: tuple[float, float, float] | None = None  # MicaSense a1, a2, a3
    p_cam: float = 1.0
    vignetting: str = ""  # "", "divide" (MicaSense) or "multiply" (DJI)
    vig_center: tuple[float, float] = (0.0, 0.0)
    vig_coeffs: list[float] = field(default_factory=list)
    irradiance: float | None = None

    def vignetting_map(self, shape) -> np.ndarray | None:
        if not self.vignetting or not self.vig_coeffs:
            return None
        h, w = shape
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.hypot(x - self.vig_center[0], y - self.vig_center[1])
        poly = np.ones_like(r)
        rk = np.ones_like(r)
        for k in self.vig_coeffs:
            rk = rk * r
            poly += np.float32(k) * rk
        return 1.0 / poly if self.vignetting == "divide" else poly


def exif_exposure(path) -> tuple[float | None, float | None, float | None]:
    """(exposure time s, ISO gain, black level) from the EXIF of a TIFF or JPEG."""
    with Image.open(path) as im:
        ex = im.getexif()
        sub = ex.get_ifd(0x8769)
    te = sub.get(33434) or ex.get(33434)
    iso = sub.get(34855) or ex.get(34855)
    black = ex.get(50714)
    if isinstance(iso, (tuple, list)):
        iso = iso[0]
    if isinstance(black, (tuple, list)):
        black = sum(map(float, black)) / max(len(black), 1)
    return (float(te) if te else None, float(iso) / 100.0 if iso else None,
            float(black) if black is not None else None)


def calibration_from_metadata(path: Path, xmp: dict, use_vignetting: bool = True) -> BandCalibration:
    te, gain, black = exif_exposure(path)
    c = BandCalibration()
    c.exposure_s = te or 1.0
    c.gain = gain or 1.0
    bl = _floats(xmp_get(xmp, "Camera:BlackLevel", "drone-dji:BlackLevel"))
    c.black = sum(bl) / len(bl) if bl else (black or 0.0)
    rad = _floats(xmp_get(xmp, "Camera:RadiometricCalibration"))
    c.a = tuple(rad[:3]) if len(rad) >= 3 else None
    c.p_cam = _float(xmp_get(xmp, "drone-dji:SensorGainAdjustment", "Camera:SensorGainAdjustment"), 1.0)
    c.irradiance = _float(xmp_get(xmp, "Camera:Irradiance", "drone-dji:Irradiance"))
    if use_vignetting:
        poly = _floats(xmp_get(xmp, "Camera:VignettingPolynomial"))
        if poly:
            c.vignetting, c.vig_coeffs = "divide", poly
            c.vig_center = tuple(_floats(xmp_get(xmp, "Camera:VignettingCenter"))[:2]) or (0.0, 0.0)
        else:
            dji = _floats(xmp_get(xmp, "drone-dji:VignettingData", "Camera:VignettingData"))
            if dji:
                c.vignetting, c.vig_coeffs = "multiply", dji
                c.vig_center = (_float(xmp_get(xmp, "drone-dji:CalibratedOpticalCenterX"), 0.0),
                                _float(xmp_get(xmp, "drone-dji:CalibratedOpticalCenterY"), 0.0))
    return c


def read_raw(path) -> tuple[np.ndarray, int]:
    """Band image as float32 digital numbers, with the bit depth of its storage."""
    with Image.open(path) as im:
        arr = np.asarray(im)
    if arr.ndim == 3:  # a band stored as RGB: take the first channel
        arr = arr[:, :, 0]
    return arr.astype(np.float32), (16 if arr.dtype.itemsize >= 2 else 8)


def to_value(dn: np.ndarray, bits: int, cal: BandCalibration) -> np.ndarray:
    """Calibrated value (radiance-like) of a band image; NaN where saturated."""
    p = (dn - np.float32(cal.black)) / np.float32(2 ** bits)
    sat = dn >= np.float32(2 ** bits - 1)
    v = p / np.float32(cal.gain * cal.exposure_s) * np.float32(cal.p_cam)
    if cal.a is not None:
        a1, a2, a3 = cal.a
        y = np.arange(dn.shape[0], dtype=np.float32)[:, None]
        te = cal.exposure_s
        v = v * np.float32(a1) * te / (te + a2 * y - a3 * te * y)
    vig = cal.vignetting_map(dn.shape)
    if vig is not None:
        v = v * vig
    v = v.astype(np.float32)
    v[sat] = np.nan
    return v


def panel_factor(values: np.ndarray, reflectance: float, irradiance: float | None, window: float = 0.2) -> float:
    """``k_band`` from an image of a panel that fills its centre."""
    h, w = values.shape
    dh, dw = max(1, int(h * window / 2)), max(1, int(w * window / 2))
    centre = values[h // 2 - dh:h // 2 + dh, w // 2 - dw:w // 2 + dw]
    m = float(np.nanmedian(centre))
    if not math.isfinite(m) or m <= 0:
        raise ValueError("the panel image has no usable values in its centre")
    return reflectance * (irradiance or 1.0) / m


def reflectance(values: np.ndarray, k_band: float, irradiance: float | None) -> np.ndarray:
    return (values * np.float32(k_band / (irradiance or 1.0))).astype(np.float32)

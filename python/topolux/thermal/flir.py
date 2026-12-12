"""FLIR radiometric JPEG (R-JPEG) reader and raw-to-temperature conversion.

A FLIR R-JPEG carries an FFF file split over APP1 segments that start with
``FLIR\\0``. The FFF holds a record directory; record type 1 is the raw
thermal image (16-bit, often as a byte-swapped PNG) and record type 0x20 the
camera information with the Planck constants and the object parameters
(emissivity, distance, reflected and atmospheric temperature, humidity).

The conversion follows the published FLIR model (as in exiftool's FLIR
documentation and the Thermimage R package): the raw signal of the object
is what remains after removing the reflected, atmospheric and window
contributions, and the inverse Planck function gives its temperature.
"""

from __future__ import annotations

import io
import math
import struct
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class FlirParams:
    emissivity: float = 1.0
    distance: float = 1.0  # m
    reflected_c: float = 20.0
    atmosphere_c: float = 20.0
    window_c: float = 20.0
    window_transmission: float = 1.0
    humidity: float = 0.5  # 0-1
    R1: float = 21106.77
    B: float = 1501.0
    F: float = 1.0
    O: float = -7340.0  # noqa: E741  (FLIR name of the Planck offset)
    R2: float = 0.012545258
    alpha1: float = 0.006569
    alpha2: float = 0.01262
    beta1: float = -0.002276
    beta2: float = -0.00667
    X: float = 1.9
    model: str = ""


class NotRadiometric(ValueError):
    pass


def _fff_from_jpeg(data: bytes) -> bytes:
    """Concatenated FFF payload of the FLIR APP1 segments of a JPEG."""
    if data[:2] != b"\xff\xd8":
        raise NotRadiometric("not a JPEG file")
    parts: list[tuple[int, bytes]] = []
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            break
        marker = data[i + 1]
        if marker in (0xD9, 0xDA):  # end of image, start of scan
            break
        length = struct.unpack(">H", data[i + 2:i + 4])[0]
        seg = data[i + 4:i + 2 + length]
        if marker == 0xE1 and seg[:5] == b"FLIR\x00":
            parts.append((seg[6], seg[8:]))
        i += 2 + length
    if not parts:
        raise NotRadiometric("no FLIR radiometric data in the JPEG")
    return b"".join(p for _, p in sorted(parts, key=lambda x: x[0]))


def _records(fff: bytes) -> dict[int, bytes]:
    if fff[:4] != b"FFF\x00":
        raise NotRadiometric("FLIR data does not start with an FFF header")
    off, n = struct.unpack(">II", fff[24:32])
    if off > len(fff) or n > 1000:  # little-endian header (rare)
        off, n = struct.unpack("<II", fff[24:32])
    out = {}
    for k in range(n):
        e = fff[off + 32 * k:off + 32 * (k + 1)]
        if len(e) < 20:
            break
        rtype, _sub, _ver, _id, roff, rlen = struct.unpack(">HHIIII", e[:20])
        if rtype and roff + rlen <= len(fff):
            out.setdefault(rtype, fff[roff:roff + rlen])
    return out


def _order(rec: bytes) -> str:
    return "<" if struct.unpack("<H", rec[:2])[0] == 2 else ">"


def _raw_image(rec: bytes) -> np.ndarray:
    bo = _order(rec)
    w, h = struct.unpack(bo + "HH", rec[2:6])
    payload = rec[32:]
    if payload[:8] == b"\x89PNG\r\n\x1a\n":
        with Image.open(io.BytesIO(payload)) as im:
            arr = np.asarray(im).astype(np.uint16)
        return arr.byteswap()  # FLIR writes little-endian words into the big-endian PNG
    arr = np.frombuffer(payload[:2 * w * h], dtype=np.dtype(np.uint16).newbyteorder(bo))
    return arr.reshape(h, w).astype(np.uint16)


def _camera_info(rec: bytes) -> FlirParams:
    bo = _order(rec)

    def f(o):
        return struct.unpack(bo + "f", rec[o:o + 4])[0]

    rh = f(0x3C)
    model = rec[0xD4:0xF4].split(b"\x00", 1)[0].decode("ascii", "ignore")
    return FlirParams(
        emissivity=f(0x20), distance=f(0x24), reflected_c=f(0x28) - 273.15, atmosphere_c=f(0x2C) - 273.15,
        window_c=f(0x30) - 273.15, window_transmission=f(0x34), humidity=rh / 100.0 if rh > 2 else rh,
        R1=f(0x58), B=f(0x5C), F=f(0x60), alpha1=f(0x70), alpha2=f(0x74), beta1=f(0x78), beta2=f(0x7C),
        X=f(0x80), O=float(struct.unpack(bo + "i", rec[0x308:0x30C])[0]), R2=f(0x30C), model=model,
    )


def read_flir(path) -> tuple[np.ndarray, FlirParams]:
    """Raw 16-bit thermal image and camera parameters of a FLIR R-JPEG."""
    recs = _records(_fff_from_jpeg(Path(path).read_bytes()))
    if 1 not in recs or 0x20 not in recs:
        raise NotRadiometric(f"{path}: FLIR data without raw image or camera information")
    return _raw_image(recs[1]), _camera_info(recs[0x20])


def _tau(p: FlirParams) -> float:
    """Atmospheric transmission over half the object distance."""
    t = p.atmosphere_c
    h2o = p.humidity * math.exp(1.5587 + 0.06939 * t - 0.00027816 * t * t + 0.00000068455 * t ** 3)
    d = math.sqrt(max(p.distance, 0.0) / 2.0)
    s = math.sqrt(h2o)
    return (p.X * math.exp(-d * (p.alpha1 + p.beta1 * s)) + (1 - p.X) * math.exp(-d * (p.alpha2 + p.beta2 * s)))


def _planck_raw(t_c: float, p: FlirParams) -> float:
    return p.R1 / (p.R2 * (math.exp(p.B / (t_c + 273.15)) - p.F)) - p.O


def raw_to_celsius(raw: np.ndarray, p: FlirParams) -> np.ndarray:
    """Object temperature (deg C) of raw thermal values."""
    e = p.emissivity
    tau = _tau(p)
    irt = p.window_transmission
    emiss_wind = 1 - irt
    refl_wind = 0.0
    r_refl1 = _planck_raw(p.reflected_c, p)
    r_atm1 = _planck_raw(p.atmosphere_c, p)
    r_wind = _planck_raw(p.window_c, p)
    r_refl2 = r_refl1
    r_atm2 = r_atm1
    a = (1 - e) / e
    obj = (raw.astype(np.float64) / e / tau / irt / tau
           - a * r_refl1
           - (1 - tau) / e / tau * r_atm1
           - emiss_wind / e / tau / irt * r_wind
           - refl_wind / e / tau / irt * r_refl2
           - (1 - tau) / e / tau / irt / tau * r_atm2)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = p.B / np.log(p.R1 / (p.R2 * (obj + p.O)) + p.F) - 273.15
    return t.astype(np.float32)


def celsius_to_raw(t_c: np.ndarray, p: FlirParams) -> np.ndarray:
    """Inverse of :func:`raw_to_celsius` (used to make test images)."""
    e = p.emissivity
    tau = _tau(p)
    irt = p.window_transmission
    obj = p.R1 / (p.R2 * (np.exp(p.B / (np.asarray(t_c, np.float64) + 273.15)) - p.F)) - p.O
    r_refl, r_atm, r_wind = (_planck_raw(x, p) for x in (p.reflected_c, p.atmosphere_c, p.window_c))
    rest = ((1 - e) / e * r_refl + (1 - tau) / e / tau * r_atm + (1 - irt) / e / tau / irt * r_wind
            + (1 - tau) / e / tau / irt / tau * r_atm)
    return (obj + rest) * e * tau * irt * tau


def with_overrides(p: FlirParams, **kw) -> FlirParams:
    return replace(p, **{k: v for k, v in kw.items() if v is not None})

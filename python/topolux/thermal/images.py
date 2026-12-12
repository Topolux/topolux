"""Temperature images from radiometric thermal cameras.

Two inputs are read:

* FLIR radiometric JPEG (R-JPEG): raw sensor values and the camera's Planck
  constants are in the file; temperatures follow from the FLIR model with
  the object parameters (emissivity, distance, reflected temperature, ...).
* TIFF temperature images, e.g. from a camera that writes them directly or
  from the maker's own converter. Float TIFFs are read as degrees Celsius,
  integer TIFFs as centikelvin unless a scale and offset are given.

SfM runs on 8-bit copies made with one temperature stretch for all images:
the palette JPEG a camera writes is rescaled per image, which makes the same
surface look different from one image to the next.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from topolux.thermal import flir

_JPEG = {".jpg", ".jpeg"}


@dataclass
class ThermalOptions:
    emissivity: float | None = None
    distance: float | None = None
    reflected_temperature: float | None = None
    atmosphere_temperature: float | None = None
    humidity: float | None = None  # 0-1
    tiff_scale: float | None = None
    tiff_offset: float | None = None

    @classmethod
    def from_config(cls, th) -> ThermalOptions:
        return cls(th.emissivity, th.distance, th.reflected_temperature, th.atmosphere_temperature, th.humidity,
                   th.tiff_scale, th.tiff_offset)


def read_temperature(path, opt: ThermalOptions | None = None) -> tuple[np.ndarray, dict]:
    """Temperature image (float32, deg C, NaN where invalid) and what was used to make it."""
    opt = opt or ThermalOptions()
    path = Path(path)
    if path.suffix.lower() in _JPEG:
        raw, params = flir.read_flir(path)
        params = flir.with_overrides(params, emissivity=opt.emissivity, distance=opt.distance,
                                     reflected_c=opt.reflected_temperature,
                                     atmosphere_c=opt.atmosphere_temperature, humidity=opt.humidity)
        t = flir.raw_to_celsius(raw, params)
        info = {"source": "flir", "model": params.model, "emissivity": params.emissivity,
                "distance": params.distance, "reflected_c": params.reflected_c}
    else:
        with Image.open(path) as im:
            arr = np.asarray(im)
        if arr.ndim == 3:
            raise ValueError(f"{path.name}: thermal TIFFs must have one band")
        floating = arr.dtype.kind == "f"
        scale = opt.tiff_scale if opt.tiff_scale is not None else (1.0 if floating else 0.01)
        offset = opt.tiff_offset if opt.tiff_offset is not None else (0.0 if floating else -273.15)
        t = arr.astype(np.float32) * np.float32(scale) + np.float32(offset)
        if not floating:
            t[arr == 0] = np.nan  # 0 is the usual no-data value of integer temperature images
        info = {"source": "tiff", "scale": scale, "offset": offset}
    t[(t < -100) | (t > 1500)] = np.nan
    return t.astype(np.float32), info


def stretch_limits(files, opt: ThermalOptions | None = None, sample: int = 24) -> tuple[float, float]:
    files = list(files)
    pick = [files[i] for i in np.linspace(0, len(files) - 1, min(sample, len(files))).astype(int)]
    v = np.concatenate([read_temperature(f, opt)[0][::2, ::2].ravel() for f in pick])
    v = v[np.isfinite(v)]
    if not len(v):
        raise ValueError("no valid temperatures in the thermal images")
    lo, hi = np.percentile(v, [0.5, 99.5])
    return float(lo), float(max(hi, lo + 0.5))


def write_8bit(files, root: Path, out_dir: Path, opt: ThermalOptions | None = None,
               limits: tuple[float, float] | None = None) -> Path:
    """8-bit copies of the temperature images under ``out_dir`` with the same relative names."""
    lo, hi = limits or stretch_limits(files, opt)
    for f in files:
        dst = out_dir / Path(f).relative_to(root)
        if dst.exists() and dst.stat().st_mtime >= Path(f).stat().st_mtime:
            continue
        t, _ = read_temperature(f, opt)
        img = Image.fromarray((np.clip(np.nan_to_num((t - lo) / (hi - lo)), 0, 1) * 255 + 0.5).astype(np.uint8))
        with Image.open(f) as src:
            size = src.size
        if img.size != size:  # raw sensor image smaller than the JPEG it sits in
            img = img.resize(size, Image.BILINEAR)
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst, **({"quality": 95} if dst.suffix.lower() in _JPEG else {}))
    return out_dir


# black - purple - red - orange - yellow - white, for temperature previews
_IRON = np.array([[0, 0, 10], [70, 0, 120], [170, 20, 110], [230, 80, 20], [250, 170, 10], [255, 240, 140],
                  [255, 255, 255]], np.float32)


def colourize(t: np.ndarray, lo: float, hi: float) -> np.ndarray:
    x = np.clip((np.nan_to_num(t) - lo) / max(hi - lo, 1e-6), 0, 1) * (len(_IRON) - 1)
    i = np.minimum(x.astype(int), len(_IRON) - 2)
    f = (x - i)[..., None]
    rgb = _IRON[i] * (1 - f) + _IRON[i + 1] * f
    out = np.zeros(t.shape + (4,), np.uint8)
    ok = np.isfinite(t)
    out[ok, :3] = rgb[ok].astype(np.uint8)
    out[ok, 3] = 255
    return out

"""Band-to-band alignment of the images of one capture.

The bands of a multispectral camera come from separate lenses, so their
images are offset by a few pixels, slightly differently at each flying
height. The offset of a band to the reference band is measured by phase
correlation of gradient images (gradients look alike in all bands, the
brightness does not), as the median over a sample of captures, and refined
per capture where the correlation is clear.
"""

from __future__ import annotations

import numpy as np


def gradient(img: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(img.astype(np.float32), nan=float(np.nanmedian(img)) if np.isfinite(img).any() else 0.0)
    gy = np.zeros_like(a)
    gx = np.zeros_like(a)
    gy[1:-1] = a[2:] - a[:-2]
    gx[:, 1:-1] = a[:, 2:] - a[:, :-2]
    g = np.hypot(gx, gy)
    return g / (np.std(g) + 1e-12)


def _centre_crop(a: np.ndarray, size: int) -> np.ndarray:
    h, w = a.shape
    s0, s1 = min(h, size), min(w, size)
    r0, c0 = (h - s0) // 2, (w - s1) // 2
    return a[r0:r0 + s0, c0:c0 + s1]


def phase_correlate(ref: np.ndarray, moving: np.ndarray, crop: int = 1024) -> tuple[float, float, float]:
    """Shift (dy, dx) with ``ref[y, x] ~ moving[y - dy, x - dx]`` and the peak strength.

    The strength is the correlation peak over the mean of the surface; values
    above about 10 indicate a reliable match.
    """
    a = _centre_crop(gradient(ref), crop)
    b = _centre_crop(gradient(moving), crop)
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    fa = np.fft.rfft2(a * win)
    fb = np.fft.rfft2(b * win)
    cross = fa * np.conj(fb)
    cross /= np.abs(cross) + 1e-9
    corr = np.fft.irfft2(cross, s=(h, w))
    k = int(np.argmax(corr))
    py, px = divmod(k, w)

    def sub(c_m, c_0, c_p):
        # Foroosh et al. (2002): subpixel peak of a phase-only correlation
        side, sign = (c_p, 1.0) if c_p >= c_m else (c_m, -1.0)
        if side <= 0 or c_0 <= 0:
            return 0.0
        for d in (side / (side + c_0), side / (side - c_0) if side != c_0 else 2.0):
            if 0.0 <= d < 1.0:
                return sign * d
        return 0.0

    dy = py + sub(corr[(py - 1) % h, px], corr[py, px], corr[(py + 1) % h, px])
    dx = px + sub(corr[py, (px - 1) % w], corr[py, px], corr[py, (px + 1) % w])
    dy = dy - h if dy > h / 2 else dy
    dx = dx - w if dx > w / 2 else dx
    strength = float(corr[py, px] / (np.abs(corr).mean() + 1e-12))
    return float(dy), float(dx), strength


def shift_image(img: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """``out[y, x] = img[y - dy, x - dx]`` with bilinear interpolation; NaN outside."""
    h, w = img.shape
    iy, ix = int(np.floor(dy)), int(np.floor(dx))
    fy, fx = dy - iy, dx - ix
    src = img.astype(np.float32)
    pad = np.full((h + 2, w + 2), np.nan, np.float32)
    pad[1:-1, 1:-1] = src

    def take(oy, ox):  # out[y, x] = img[y - oy, x - ox]
        out = np.full((h, w), np.nan, np.float32)
        y0, y1 = max(0, oy - 1), min(h, h + oy + 1)
        x0, x1 = max(0, ox - 1), min(w, w + ox + 1)
        if y1 > y0 and x1 > x0:
            out[y0:y1, x0:x1] = pad[y0 - oy + 1:y1 - oy + 1, x0 - ox + 1:x1 - ox + 1]
        return out

    a = take(iy, ix)
    if fy == 0 and fx == 0:
        return a
    b = take(iy, ix + 1)
    c = take(iy + 1, ix)
    d = take(iy + 1, ix + 1)
    return ((1 - fy) * (1 - fx) * a + (1 - fy) * fx * b + fy * (1 - fx) * c + fy * fx * d).astype(np.float32)


def robust_offsets(samples: list[tuple[float, float, float]], min_strength: float = 8.0) -> tuple[float, float]:
    good = [(dy, dx) for dy, dx, s in samples if s >= min_strength] or [(dy, dx) for dy, dx, _ in samples]
    if not good:
        return 0.0, 0.0
    arr = np.array(good)
    return float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))


def block_mean(img: np.ndarray, factor: int) -> np.ndarray:
    """Average ``factor`` x ``factor`` blocks (linear quantities such as reflectance)."""
    if factor <= 1:
        return img
    h, w = img.shape[:2]
    h2, w2 = h // factor, w // factor
    a = img[:h2 * factor, :w2 * factor]
    return a.reshape(h2, factor, w2, factor, *a.shape[2:]).mean(axis=(1, 3)).astype(np.float32)

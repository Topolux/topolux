"""Pixel statistics of one photo for the photo check: sharpness, exposure and a thumbnail.

JPEG photos are decoded at half or quarter size by OpenCV, which is several
times faster than a full decode and keeps enough detail to see motion blur.
HEIC/HEIF and RAW photos go through Pillow (pi-heif) and rawpy, the same
readers the import step uses, so phone photos are checked like any other.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from topolux.io import formats

EDGE_CONTRAST = 24  # grey levels an edge must span within EDGE_WINDOW to be measured
EDGE_WINDOW = 7  # pixels
EDGE_MIN_PIXELS = 300  # fewer edge pixels: the photo has too few edges to measure
EDGE_PERCENTILE = 95
MATCH_SIDE = 640  # photos are matched at about this size
MATCH_MARGIN = 0.1  # search margin around the GPS guess, share of the photo size
MATCH_SCORE = 0.5  # lowest normalised correlation of a match
MIN_SHARED = 0.15  # least shared area of a pair, share of the photo
STATS_VERSION = 4  # bump when the statistics change, so cached ones are measured again
DARK_LEVEL = 2  # grey levels at or below this count as clipped shadows
BRIGHT_LEVEL = 253  # and at or above this as clipped highlights
THUMB = (32, 24)  # width, height of the thumbnail used to find near copies
MAX_SIDE = 4000  # photos are reduced until their longer side is at most this


def laplacian(g: np.ndarray) -> np.ndarray:
    """4-neighbour Laplacian of a grey image (the same kernel as the video key frame filter)."""
    f = g.astype(np.float32)
    return -4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]


def edge_sharpness(g: np.ndarray, min_contrast: int = EDGE_CONTRAST,
                   min_pixels: int = EDGE_MIN_PIXELS) -> float | None:
    """How steep the photo's edges are: used when a photo has no overlapping neighbour to compare with.

    For every pixel near an edge (grey values spanning at least ``min_contrast``
    within EDGE_WINDOW pixels) the gradient is divided by that span, which gives
    the edge's steepness regardless of its contrast; blur widens edges and
    lowers it. The 95th percentile is kept. Only edge pixels count, so plain
    fields or water do not read as blur, but a scene with soft edges only does;
    this is why overlapping neighbours are compared first (:func:`pair_energies`).
    """
    import cv2

    f = g.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3) / 8
    kernel = np.ones((EDGE_WINDOW, EDGE_WINDOW), np.uint8)
    span = cv2.dilate(g, kernel).astype(np.float32) - cv2.erode(g, kernel)
    m = span >= min_contrast
    if np.count_nonzero(m) < min_pixels:
        return None
    return round(float(np.percentile(np.hypot(gx[m], gy[m]) / span[m], EDGE_PERCENTILE)), 4)


def directional_energy(g: np.ndarray) -> list[float]:
    """Mean squared second difference across x, the diagonal, y and the other diagonal.

    Fine detail is what blur removes first, and motion blur removes it along
    one direction only, so the four directions are kept apart.
    """
    f = g.astype(np.float32)
    c = 2 * f[1:-1, 1:-1]
    diffs = (f[1:-1, 2:] - c + f[1:-1, :-2], f[2:, 2:] - c + f[:-2, :-2],
             f[2:, 1:-1] - c + f[:-2, 1:-1], f[2:, :-2] - c + f[:-2, 2:])
    return [float(np.mean(d * d)) for d in diffs]


def match_shift(a: np.ndarray, b: np.ndarray, guess=None) -> tuple[float, float, float] | None:
    """Shift (x, y) with ``b[y, x]`` showing ``a[y + sy, x + sx]``, and the match score.

    The photos are compared at about MATCH_SIDE pixels. With a ``guess`` (from
    the GPS positions) a large central part of the expected overlap is searched
    for near the guess; without one, the central half of ``a`` is searched for
    in all of ``b``. None when no good match is found (turns, other views).
    """
    import cv2

    if a.shape != b.shape:
        return None
    h, w = a.shape
    k = max(1, int(np.ceil(max(h, w) / MATCH_SIDE)))
    sa = cv2.resize(a, (w // k, h // k), interpolation=cv2.INTER_AREA)
    sb = cv2.resize(b, (w // k, h // k), interpolation=cv2.INTER_AREA)
    hs, ws = sa.shape
    if guess is not None:
        gx, gy = guess[0] / k, guess[1] / k
        mx, my = MATCH_MARGIN * ws, MATCH_MARGIN * hs
        x0, x1 = max(0.0, gx) + mx, min(ws, ws + gx) - mx
        y0, y1 = max(0.0, gy) + my, min(hs, hs + gy) - my
        if x1 - x0 < 0.2 * ws or y1 - y0 < 0.2 * hs:
            return None
        x0, x1, y0, y1 = int(x0), int(x1), int(y0), int(y1)
        bx0, by0 = int(max(0.0, x0 - gx - mx)), int(max(0.0, y0 - gy - my))
        bx1, by1 = int(min(ws, x1 - gx + mx)), int(min(hs, y1 - gy + my))
    else:
        x0, y0, x1, y1 = ws // 4, hs // 4, ws - ws // 4, hs - hs // 4
        bx0, by0, bx1, by1 = 0, 0, ws, hs
    tpl, region = sa[y0:y1, x0:x1], sb[by0:by1, bx0:bx1]
    if region.shape[0] < tpl.shape[0] or region.shape[1] < tpl.shape[1] or float(tpl.std()) < 2.0:
        return None
    _, score, _, loc = cv2.minMaxLoc(cv2.matchTemplate(region, tpl, cv2.TM_CCOEFF_NORMED))
    if score < MATCH_SCORE:
        return None
    return float((x0 - bx0 - loc[0]) * k), float((y0 - by0 - loc[1]) * k), float(score)


def pair_energies(a: np.ndarray, b: np.ndarray, guess=None) -> dict | None:
    """Fine detail of two overlapping photos over the ground both show.

    Comparing the same ground removes the scene from the comparison: a photo
    whose detail is well below its neighbours' over the same area is blurred.
    """
    m = match_shift(a, b, guess)
    if m is None:
        return None
    sx, sy, score = m
    h, w = a.shape
    ix, iy = int(round(sx)), int(round(sy))
    ax0, ax1, ay0, ay1 = max(0, ix), min(w, w + ix), max(0, iy), min(h, h + iy)
    if (ax1 - ax0) * (ay1 - ay0) < MIN_SHARED * w * h:
        return None
    ca = a[ay0:ay1, ax0:ax1]
    cb = b[ay0 - iy:ay1 - iy, ax0 - ix:ax1 - ix]
    return {"a": _contrast_free(ca), "b": _contrast_free(cb), "shift": [sx, sy], "score": round(score, 3)}


def _contrast_free(g: np.ndarray) -> list[float]:
    """Directional detail energy divided by the crop's contrast (variance).

    A darker or flatter exposure scales detail and contrast alike, so the
    ratio of two photos then only reflects sharpness.
    """
    var = float(np.asarray(g, np.float32).var())
    return [e / max(var, 1e-6) for e in directional_energy(g)]


def _reduction(width: int, height: int) -> int:
    """Decode factor (1, 2, 4 or 8): the largest that keeps detail, reducing to at most MAX_SIDE."""
    side = max(width, height, 1)
    k = 1
    while k < 8 and side / k > MAX_SIDE:
        k *= 2
    return max(k, 2) if side >= 3000 else k


def _grey_opencv(buf: np.ndarray, k: int):
    import cv2

    flag = {1: cv2.IMREAD_GRAYSCALE, 2: cv2.IMREAD_REDUCED_GRAYSCALE_2, 4: cv2.IMREAD_REDUCED_GRAYSCALE_4,
            8: cv2.IMREAD_REDUCED_GRAYSCALE_8}[k]
    g = cv2.imdecode(buf, flag | cv2.IMREAD_IGNORE_ORIENTATION)
    return g


def _grey_pillow(path: Path, k: int) -> np.ndarray:
    from PIL import Image

    s = path.suffix.lower()
    if s in formats.RAW_EXTENSIONS:
        import rawpy  # type: ignore[import-not-found]

        with rawpy.imread(str(path)) as raw:
            rgb = raw.postprocess(use_camera_wb=True, output_bps=8, half_size=k >= 2)
        im = Image.fromarray(rgb)
        k = max(1, k // 2)
    else:
        if s in formats.HEIF_EXTENSIONS:
            formats.register()
        im = Image.open(path)
    with im:
        g = im.convert("L")
        if k > 1:
            g = g.reduce(k)
        return np.asarray(g)


def grey_image(path: str | Path, width: int = 0, height: int = 0) -> tuple[np.ndarray, str]:
    """Reduced grey image and a digest of the file's bytes."""
    path = Path(path)
    data = np.fromfile(path, dtype=np.uint8)
    digest = hashlib.blake2b(data.tobytes(), digest_size=16).hexdigest()
    k = _reduction(width, height) if width and height else 2
    g = None
    if path.suffix.lower() in formats.NATIVE_EXTENSIONS:
        g = _grey_opencv(data, k)
    if g is None:
        g = _grey_pillow(path, k)
    if g.dtype != np.uint8:  # 16-bit TIFF
        g = (g.astype(np.float64) / max(1.0, float(g.max())) * 255).astype(np.uint8)
    return g, digest


def thumbnail(g: np.ndarray, size=THUMB) -> np.ndarray:
    import cv2

    return cv2.resize(g, size, interpolation=cv2.INTER_AREA)


def image_stats(path: str | Path, width: int = 0, height: int = 0) -> dict:
    """Sharpness, exposure and a thumbnail of one photo (all JSON-ready)."""
    return grey_stats(*grey_image(path, width, height))


def grey_stats(g: np.ndarray, digest: str) -> dict:
    n = g.size
    return {
        "version": STATS_VERSION,
        "sharpness": edge_sharpness(g),
        "mean": float(g.mean()),
        "dark": float(np.count_nonzero(g <= DARK_LEVEL) / n),
        "bright": float(np.count_nonzero(g >= BRIGHT_LEVEL) / n),
        "thumb": thumbnail(g).tolist(),
        "digest": digest,
        "shape": list(g.shape),
    }

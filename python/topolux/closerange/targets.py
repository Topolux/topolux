"""Coded targets: printed ArUco markers found automatically in the images.

Marker ``7`` becomes point ``T7`` (its centre) and, when the printed marker
size is known, ``T7.0`` to ``T7.3`` (its corners, clockwise from top left as
printed). With ``scale.target_size`` every marker seen in two or more images
gives four sides and two diagonals of known length, so a few markers placed
around the object scale the model without a tape measure. Detection needs
OpenCV (``pip install opencv-python-headless``).
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from topolux.core.model import ControlObservation

log = logging.getLogger(__name__)


class TargetError(RuntimeError):
    pass


def _cv2():
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise TargetError("coded targets need OpenCV: pip install opencv-python-headless") from exc
    if not hasattr(cv2, "aruco"):
        raise TargetError("this OpenCV has no ArUco module; pip install opencv-python-headless")
    return cv2


def _detector(dictionary: str):
    cv2 = _cv2()
    try:
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    except AttributeError as exc:
        raise TargetError(f"unknown ArUco dictionary {dictionary!r}, e.g. DICT_4X4_50, DICT_5X5_100") from exc
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(d, params)


def detect(path: Path, dictionary: str = "DICT_4X4_50", max_side: int = 4000) -> dict[int, np.ndarray]:
    """Markers in one image: {id: corners (4, 2) in pixels of the full image}."""
    cv2 = _cv2()
    from PIL import Image

    with Image.open(path) as im:
        g = np.asarray(im.convert("L"))
    scale = 1.0
    if max(g.shape) > max_side:
        scale = max_side / max(g.shape)
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    corners, ids, _ = _detector(dictionary).detectMarkers(g)
    out: dict[int, np.ndarray] = {}
    if ids is None:
        return out
    seen: dict[int, int] = {}
    for c, i in zip(corners, ids.ravel()):
        seen[int(i)] = seen.get(int(i), 0) + 1
        # OpenCV corners are in pixel-centre-at-integer coordinates; Topolux puts pixel centres at +0.5
        out[int(i)] = (np.asarray(c, np.float64).reshape(4, 2) + 0.5) / scale
    # a marker id found twice in one image is ambiguous (two printed copies): drop it
    return {i: c for i, c in out.items() if seen[i] == 1}


def observations(image_root: Path, names, dictionary: str = "DICT_4X4_50", corners: bool = False,
                 threads: int = 4, progress=None) -> list[ControlObservation]:
    """Detect markers in all images; centre (and corner) measurements in pixel-centre convention."""
    names = list(names)

    def one(name):
        try:
            return name, detect(Path(image_root) / name, dictionary)
        except (OSError, ValueError) as exc:
            log.warning("cannot read %s for targets: %s", name, exc)
            return name, {}

    obs: list[ControlObservation] = []
    with ThreadPoolExecutor(max_workers=max(1, min(threads, 8))) as ex:
        for k, (name, found) in enumerate(ex.map(one, names)):
            if progress:
                progress(k / max(1, len(names)), f"targets: image {k + 1} of {len(names)}")
            for mid, c in sorted(found.items()):
                obs.append(ControlObservation(f"T{mid}", name, tuple(float(v) for v in c.mean(0))))
                if corners:
                    for j in range(4):
                        obs.append(ControlObservation(f"T{mid}.{j}", name, (float(c[j, 0]), float(c[j, 1]))))
    return obs


def marker_distances(names, size: float, sigma: float | None = None) -> list[dict]:
    """Known distances between the corners of each marker printed with side ``size`` (m)."""
    ids = sorted({n.split(".")[0] for n in names if n.startswith("T") and "." in n})
    sig = sigma if sigma is not None else max(0.0005, 0.005 * size)
    out = []
    for t in ids:
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
            out.append({"a": f"{t}.{a}", "b": f"{t}.{b}", "length": size, "sigma": sig, "check": False,
                        "auto": True})
        for a, b in ((0, 2), (1, 3)):
            out.append({"a": f"{t}.{a}", "b": f"{t}.{b}", "length": size * np.sqrt(2.0), "sigma": sig,
                        "check": False, "auto": True})
    return out

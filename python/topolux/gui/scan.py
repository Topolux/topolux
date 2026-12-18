"""Look at a photo folder before a project exists, without any Qt import.

The new-project wizard uses this to show what Topolux found (camera, GPS,
RTK, area) and to suggest a coordinate system and control files.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from topolux.core.config import ProjectSection

IMAGE_EXTENSIONS = tuple(ProjectSection().image_extensions)
# a folder with one of these names holds the photos; the project goes one level up
IMAGE_FOLDER_NAMES = {"images", "image", "img", "imgs", "photos", "photo", "pictures", "dcim", "fotograflar",
                      "fotoğraflar", "foto", "fotolar", "resimler", "goruntuler", "görüntüler"}

_TUREF_TM = {27: 5253, 30: 5254, 33: 5255, 36: 5256, 39: 5257, 42: 5258, 45: 5259}
_KNOWN_NAMES = {f"EPSG:{code}": f"TUREF / TM{cm}" for cm, code in _TUREF_TM.items()}
_KNOWN_NAMES.update({"EPSG:4326": "WGS 84 (geographic)", "EPSG:4979": "WGS 84 (geographic 3D)"})


@dataclass
class SurveyScan:
    folder: Path
    images: list[Path] = field(default_factory=list)
    cameras: Counter = field(default_factory=Counter)  # "Make Model" -> count
    sizes: Counter = field(default_factory=Counter)  # (w, h) -> count
    with_gps: int = 0
    rtk_fixed: int = 0
    lat: float | None = None
    lon: float | None = None
    alt: float | None = None
    extent_m: float | None = None  # diagonal of the camera positions
    focal_35mm: float | None = None
    gps: list[tuple[float, float]] = field(default_factory=list)  # (lat, lon) of each photo with GPS
    control: Path | None = None
    observations: Path | None = None
    control_crs: str | None = None  # coordinate system the control points fit, if found
    warnings: list[tuple[str, dict]] = field(default_factory=list)  # (English template, values)
    videos: list[Path] = field(default_factory=list)  # videos whose key frames become photos
    video_seconds: float = 0.0  # total length of the videos
    converted: int = 0  # HEIC/HEIF and RAW photos, converted to JPEG when the project runs
    copies: int = 0  # second copies of photos in another folder, left out

    def messages(self) -> list[str]:
        """The warnings in the interface language."""
        from topolux.gui.i18n import tr

        return [tr(t, **kw) for t, kw in self.warnings]

    @property
    def count(self) -> int:
        return len(self.images)

    @property
    def camera(self) -> str:
        if not self.cameras:
            return ""
        name, _ = self.cameras.most_common(1)[0]
        return name

    @property
    def size(self) -> tuple[int, int] | None:
        return self.sizes.most_common(1)[0][0] if self.sizes else None

    @property
    def megapixels(self) -> float | None:
        s = self.size
        return s[0] * s[1] / 1e6 if s else None

    def suggestions(self) -> list[tuple[str | None, str]]:
        return suggest_crs(self.lat, self.lon)


# camera makes of drones and aerial survey cameras: their photos suggest an aerial project
DRONE_MAKES = ("dji", "hasselblad", "autel", "parrot", "skydio", "sensefly", "micasense", "yuneec", "wingtra",
               "phase one", "sentera", "slantrange", "flir")
# makes of phones and action cameras: their photos suggest a close-range project
PHONE_MAKES = ("apple", "samsung", "google", "xiaomi", "redmi", "huawei", "honor", "oneplus", "oppo", "vivo",
               "realme", "motorola", "nokia", "lge", "asus", "nothing", "fairphone", "tecno", "infinix", "gopro",
               "insta360")


def list_images(folder: str | Path, extensions=IMAGE_EXTENSIONS, recursive: bool = False) -> list[Path]:
    """Photos in ``folder``, one file per shot (a JPEG wins over the HEIC or RAW file of the same shot)."""
    from topolux.core.outputs import walk_files
    from topolux.io.formats import drop_duplicates

    folder = Path(folder)
    if not folder.is_dir():
        return []
    exts = {e.lower() for e in extensions}
    it = walk_files(folder, recursive)  # output folders of Topolux projects are left out
    return drop_duplicates(sorted(p for p in it if p.suffix.lower() in exts and not p.name.startswith(".")))


def list_videos(folder: str | Path, recursive: bool = False) -> list[Path]:
    """Videos in ``folder``, without the short clips of iPhone Live Photos (a photo of the same name)."""
    from topolux.closerange.video import VIDEO_EXTENSIONS
    from topolux.core.outputs import walk_files
    from topolux.io.formats import IMAGE_EXTENSIONS as PHOTO_EXTENSIONS

    folder = Path(folder)
    if not folder.is_dir():
        return []
    files = [p for p in walk_files(folder, recursive) if not p.name.startswith(".")]
    photos = {(p.parent, p.stem.lower()) for p in files if p.suffix.lower() in PHOTO_EXTENSIONS}
    return sorted(p for p in files if p.suffix.lower() in VIDEO_EXTENSIONS
                  and (p.parent, p.stem.lower()) not in photos and not p.parent.name.startswith("video_"))


def _video_seconds(path: Path) -> float:
    try:
        from topolux.closerange.video import probe

        return float(probe(path).duration or 0.0)
    except Exception:  # noqa: BLE001 - an unreadable video shows without its length
        return 0.0


def suggest_mode(s: SurveyScan) -> str:
    """``"aerial"`` or ``"closerange"`` for what the folder holds."""
    makes = [c.lower() for c in s.cameras]
    if s.count and s.with_gps and any(c.startswith(DRONE_MAKES) for c in makes):
        return "aerial"
    if s.videos or not s.with_gps or any(c.startswith(PHONE_MAKES) for c in makes):
        return "closerange"
    return "aerial"


def scan_folder(folder: str | Path, progress=None, threads: int = 8, recursive: bool = False,
                videos: list[Path] | None = None, images: list[Path] | None = None) -> SurveyScan:
    """Read the metadata of every photo in ``folder`` (``progress(done, total)`` is called as it goes).

    ``videos``: video files picked one by one; without it the videos in the folder are listed.
    ``images``: the photos to read (e.g. of several folders); without it those in the folder.
    """
    from concurrent.futures import ThreadPoolExecutor

    from topolux.io.formats import needs_conversion

    folder = Path(folder)
    if videos is not None:
        scan = SurveyScan(folder, [], videos=[Path(v) for v in videos])
    else:
        photos = list_images(folder, recursive=recursive) if images is None else [Path(p) for p in images]
        scan = SurveyScan(folder, photos, videos=list_videos(folder, recursive))
    scan.converted = sum(needs_conversion(p) for p in scan.images)
    scan.video_seconds = sum(_video_seconds(v) for v in scan.videos)
    metas = []
    total = scan.count
    if total:
        with ThreadPoolExecutor(max_workers=max(1, min(threads, 32))) as ex:
            for i, m in enumerate(ex.map(_safe_meta, [str(p) for p in scan.images]), 1):
                metas.append(m)
                if progress and (i % 8 == 0 or i == total):
                    progress(i, total)
    lats, lons, alts = [], [], []
    f35 = []
    for m in metas:
        if m is None:
            continue
        cam = " ".join(t for t in (m.make.strip(), m.model.strip()) if t) or "Unknown camera"
        scan.cameras[cam] += 1
        if m.width and m.height:
            scan.sizes[(m.width, m.height)] += 1
        if m.has_gps:
            scan.with_gps += 1
            lats.append(m.lat)
            lons.append(m.lon)
            scan.gps.append((m.lat, m.lon))
            if m.alt is not None:
                alts.append(m.alt)
        if m.rtk_flag is not None and m.rtk_flag >= 50:
            scan.rtk_fixed += 1
        if m.focal_35mm:
            f35.append(m.focal_35mm)
    if lats:
        scan.lat, scan.lon = sum(lats) / len(lats), sum(lons) / len(lons)
        scan.alt = sum(alts) / len(alts) if alts else None
        dy = (max(lats) - min(lats)) * 111_320.0
        dx = (max(lons) - min(lons)) * 111_320.0 * math.cos(math.radians(scan.lat))
        scan.extent_m = math.hypot(dx, dy)
    if f35:
        scan.focal_35mm = sorted(f35)[len(f35) // 2]
    if total == 0 and not scan.videos:
        scan.warnings.append(("No photos or videos in this folder.", {}))
    elif total and total < 5 and not scan.videos:
        scan.warnings.append(("Fewer than 5 photos: a 3D model needs overlapping photos of the same area.", {}))
    if scan.converted:
        scan.warnings.append(("{n} photos in HEIC or RAW format are converted to JPEG when the project runs.",
                              {"n": scan.converted}))
    if total and scan.with_gps == 0 and not scan.videos:
        scan.warnings.append(("The photos carry no GPS position. Add ground control points to georeference the "
                              "results, or the model has no real-world scale.", {}))
    elif total and scan.with_gps < total:
        missing = total - scan.with_gps
        scan.warnings.append(("{n} of {total} photos have no GPS position.", {"n": missing, "total": total}))
    if len(scan.cameras) > 1:
        scan.warnings.append(("Photos from {n} cameras; each gets its own calibration.", {"n": len(scan.cameras)}))
    scan.control, scan.observations = find_control_files(folder)
    if scan.control is not None:
        scan.control_crs = control_crs(scan.control, scan.gps)
    return scan


def _safe_meta(path: str):
    from topolux.io.exif import read_image_meta

    try:
        return read_image_meta(path)
    except Exception:  # noqa: BLE001 - an unreadable file must not stop the scan
        return None


_POINTS_RE = re.compile(r"(gcp|control|kontrol|ykn|nokta|points?)", re.I)
_OBS_RE = re.compile(r"(obs|observ|measure|olcu|ölçü|image_?points|gcp_list)", re.I)


def find_control_files(images: Path) -> tuple[Path | None, Path | None]:
    """Likely GCP coordinate and image measurement files next to the photos."""
    points = obs = None
    for d in (images, images.parent):
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if not p.is_file() or p.suffix.lower() not in (".csv", ".txt"):
                continue
            stem = p.stem
            if obs is None and _OBS_RE.search(stem) and (_POINTS_RE.search(stem) or "obs" in stem.lower()):
                obs = p
            elif points is None and _POINTS_RE.search(stem) and not _OBS_RE.search(stem):
                points = p
        if points:
            break
    return points, obs


def suggest_crs(lat: float | None, lon: float | None) -> list[tuple[str | None, str]]:
    """(code, label) choices for the target coordinate system; ``None`` means automatic UTM."""
    from topolux.georef.crs import utm_epsg

    out: list[tuple[str | None, str]] = []
    if lat is None or lon is None:
        out.append((None, "Automatic (UTM zone of the area)"))
        out.append(("EPSG:5254", "TUREF / TM30 (EPSG:5254)"))
        return out
    utm = utm_epsg(lat, lon)
    zone = utm % 100
    hemi = "N" if lat >= 0 else "S"
    if 35.5 <= lat <= 42.5 and 25.5 <= lon <= 45.0:  # Türkiye: TUREF 3-degree TM zones
        cm = min(_TUREF_TM, key=lambda c: abs(lon - c))
        out.append((f"EPSG:{_TUREF_TM[cm]}", f"TUREF / TM{cm} (EPSG:{_TUREF_TM[cm]})"))
    out.append((f"EPSG:{utm}", f"WGS 84 / UTM zone {zone}{hemi} (EPSG:{utm})"))
    if 34 <= lat <= 72 and -16 <= lon <= 40 and hemi == "N" and 28 <= zone <= 37:
        out.append((f"EPSG:{25800 + zone}", f"ETRS89 / UTM zone {zone}N (EPSG:{25800 + zone})"))
    out.append((None, "Automatic (UTM zone of the area)"))
    return out


def _candidates(lat: float, lon: float) -> list[str]:
    from topolux.georef.crs import utm_epsg

    zone = utm_epsg(lat, lon) % 100
    north = lat >= 0
    out = [c for c, _ in suggest_crs(lat, lon) if c]
    zones = [z for z in (zone - 1, zone, zone + 1) if 1 <= z <= 60]
    out += [f"EPSG:{(32600 if north else 32700) + z}" for z in zones]
    if north and 34 <= lat <= 72 and -16 <= lon <= 45:
        out += [f"EPSG:{25800 + z}" for z in zones if 28 <= z <= 38]  # ETRS89 / UTM
        out += [f"EPSG:{23000 + z}" for z in zones if 28 <= z <= 38]  # ED50 / UTM, still common in Türkiye
    if 35.5 <= lat <= 42.5 and 25.5 <= lon <= 45.0:
        out += [f"EPSG:{c}" for c in _TUREF_TM.values()]
    seen = []
    for c in out:
        if c not in seen:
            seen.append(c)
    return seen


def guess_control_crs(points, gps: list[tuple[float, float]], max_distance: float = 300.0,
                      prefer: list[str] | tuple = ()) -> str | None:
    """The coordinate system of control points ``points`` (N x 3, or x/y pairs), found by checking
    which system puts them under the photos; ``None`` when no common system fits.

    Projected systems are tried by transforming the photo positions and taking the median
    distance from each point to its nearest photo. A system in ``prefer`` (for example one
    named in the file name) is taken when it fits, even where a related system fits as well.
    """
    import numpy as np

    pts = np.asarray(points, float)
    if pts.size == 0 or not gps:
        return None
    pts = pts.reshape(len(pts), -1)[:, :2]
    g = np.asarray(gps, float)
    lat0, lon0 = float(g[:, 0].mean()), float(g[:, 1].mean())
    geo = [c for c in prefer if _is_geographic(c)]
    if np.all(np.abs(pts[:, 0]) <= 90) and np.all(np.abs(pts[:, 1]) <= 180) and geo:
        return geo[0]
    if np.all(np.abs(pts[:, 0]) <= 90) and np.all(np.abs(pts[:, 1]) <= 180):
        d = np.hypot((pts[:, 0] - lat0) * 111_320, (pts[:, 1] - lon0) * 111_320 * math.cos(math.radians(lat0)))
        if np.median(d) < 5 * max_distance:
            return "EPSG:4326"
    if np.all(np.abs(pts[:, 1]) <= 90) and np.all(np.abs(pts[:, 0]) <= 180):
        return "EPSG:4326"  # lon, lat order is read as geographic too
    try:
        from topolux.georef.crs import transform
    except ImportError:
        return None
    llh = np.column_stack([g, np.zeros(len(g))])
    best, best_d = None, max_distance
    for code in [c for c in prefer if _is_geographic(c) is False]:
        try:
            xy = transform(llh, "EPSG:4979", code)[:, :2]
        except Exception:  # noqa: BLE001 - pyproj missing or an unknown code
            continue
        d = np.sqrt(((pts[:, None, :] - xy[None, :, :]) ** 2).sum(-1)).min(1)
        if float(np.median(d)) < max_distance:
            return code
    for code in _candidates(lat0, lon0):
        try:
            xy = transform(llh, "EPSG:4979", code)[:, :2]
        except Exception:  # noqa: BLE001 - pyproj missing or an unknown code
            continue
        d = np.sqrt(((pts[:, None, :] - xy[None, :, :]) ** 2).sum(-1)).min(1)
        med = float(np.median(d))
        if med < best_d:
            best, best_d = code, med
    return best


def control_crs(points_file: Path, gps: list[tuple[float, float]], columns=None) -> str | None:
    try:
        from topolux.io.control import crs_from_name, read_points_csv

        pts = read_points_csv(points_file, columns)
    except Exception:  # noqa: BLE001
        return None
    named = crs_from_name(points_file)
    return guess_control_crs([p.xyz for p in pts.values()], gps, prefer=[named] if named else ())


def _is_geographic(code: str) -> bool | None:
    try:
        from pyproj import CRS

        return bool(CRS.from_user_input(code).is_geographic)
    except Exception:  # noqa: BLE001 - pyproj missing or an unknown code
        return None


def crs_name(code: str | None) -> str | None:
    """Readable name of a CRS code, or ``None`` when it is not a known CRS."""
    if not code:
        return None
    code = code.strip()
    if re.fullmatch(r"\d{4,6}", code):
        code = f"EPSG:{code}"
    try:
        from pyproj import CRS

        return CRS.from_user_input(code).name
    except ImportError:
        pass
    except Exception:  # noqa: BLE001 - pyproj raises CRSError for unknown codes
        return None
    if code.upper() in _KNOWN_NAMES:
        return _KNOWN_NAMES[code.upper()]
    m = re.fullmatch(r"EPSG:(32[67])(\d\d)", code.upper())
    if m and 1 <= int(m.group(2)) <= 60:
        return f"WGS 84 / UTM zone {int(m.group(2))}{'N' if m.group(1) == '326' else 'S'}"
    m = re.fullmatch(r"EPSG:258(\d\d)", code.upper())
    if m:
        return f"ETRS89 / UTM zone {int(m.group(1))}N"
    return code if re.fullmatch(r"EPSG:\d{4,6}", code.upper()) else None


def normalise_crs(code: str) -> str:
    code = code.strip()
    return f"EPSG:{code}" if re.fullmatch(r"\d{4,6}", code) else code


def default_project_dir(images: Path) -> Path:
    """Where a new project for ``images`` goes: next to an "images"-like folder, else inside it."""
    images = Path(images)
    if images.name.lower() in IMAGE_FOLDER_NAMES:
        return images.parent
    return images

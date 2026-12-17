"""Image formats beyond JPEG, PNG and TIFF: phone HEIC/HEIF photos and camera RAW files.

* HEIC/HEIF (iPhone and many Android phones) is read through ``pi-heif``
  (libheif and libde265, LGPL, decode only), which adds the format to Pillow.
* RAW (DNG, including Apple ProRAW and Android RAW, and the RAW files of
  common cameras) is developed by ``rawpy`` (LibRaw).

COLMAP reads neither, so the import stage converts such images to JPEG
copies once, keeping their EXIF (camera, focal length, time, GPS) and XMP.
Both libraries ship wheels for Windows, Linux and macOS and are installed
with Topolux, so the user never converts anything.
"""

from __future__ import annotations

import logging
from pathlib import Path

from topolux.core.files import replace_file

log = logging.getLogger(__name__)

HEIF_EXTENSIONS = (".heic", ".heif", ".hif")
RAW_EXTENSIONS = (".dng", ".cr2", ".cr3", ".nef", ".nrw", ".arw", ".raf", ".orf", ".rw2", ".pef", ".srw", ".3fr",
                  ".iiq", ".x3f")
NATIVE_EXTENSIONS = (".jpg", ".jpeg", ".tif", ".tiff", ".png")
IMAGE_EXTENSIONS = NATIVE_EXTENSIONS + HEIF_EXTENSIONS + RAW_EXTENSIONS

_registered = False


def register() -> bool:
    """Let Pillow open HEIC/HEIF files; returns False when pi-heif is missing."""
    global _registered
    if _registered:
        return True
    try:
        from pi_heif import register_heif_opener  # type: ignore[import-not-found]
    except ImportError:
        try:
            from pillow_heif import register_heif_opener  # type: ignore[import-not-found]
        except ImportError:
            return False
    register_heif_opener()
    _registered = True
    return True


def needs_conversion(path: str | Path) -> bool:
    """True for files COLMAP cannot read (HEIC/HEIF and RAW)."""
    s = Path(path).suffix.lower()
    return s in HEIF_EXTENSIONS or s in RAW_EXTENSIONS


def rank(path: str | Path) -> int:
    """Preference when one shot exists in several formats: 0 JPEG/PNG/TIFF, 1 HEIF, 2 RAW, 3 other."""
    s = Path(path).suffix.lower()
    if s in NATIVE_EXTENSIONS:
        return 0
    if s in HEIF_EXTENSIONS:
        return 1
    if s in RAW_EXTENSIONS:
        return 2
    return 3


def drop_duplicates(paths: list[Path]) -> list[Path]:
    """One file per shot: of ``IMG_1.JPG`` and ``IMG_1.DNG`` (or ``.HEIC``) keep the JPEG."""
    best: dict[tuple[Path, str], Path] = {}
    for p in paths:
        key = (p.parent, p.stem.lower())
        if key not in best or rank(p) < rank(best[key]):
            best[key] = p
    keep = set(best.values())
    return [p for p in paths if p in keep]


def _fresh_exif(exif, width: int, height: int):
    """EXIF of the converted copy: orientation 1 (pixels are stored upright) and the new size."""
    exif[0x0112] = 1
    sub = exif.get_ifd(0x8769)
    sub[0xA002] = width
    sub[0xA003] = height
    return exif


def _raw_exif(path: Path):
    """EXIF of a TIFF-based RAW file (DNG, NEF, ARW, CR2...), or an empty one."""
    from PIL import Image

    try:
        with Image.open(path) as im:
            return im.getexif()
    except Exception:  # noqa: BLE001 - other RAW containers carry no readable EXIF here
        return Image.Exif()


def _develop_raw(path: Path):
    from PIL import Image

    try:
        import rawpy  # type: ignore[import-not-found]
    except ImportError as exc:
        raise OSError(f"{path.name}: RAW images need rawpy (pip install rawpy)") from exc
    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(use_camera_wb=True, output_bps=8)
    return Image.fromarray(rgb), _raw_exif(path), None


def _open_heif(path: Path):
    from PIL import Image

    if not register():
        raise OSError(f"{path.name}: HEIC/HEIF images need pi-heif (pip install pi-heif)")
    im = Image.open(path)
    im.load()
    exif = im.getexif()
    xmp = im.info.get("xmp")
    return im.convert("RGB"), exif, xmp


def convert_to_jpeg(src: str | Path, dst: str | Path, quality: int = 95) -> Path:
    """Write ``src`` (HEIC/HEIF or RAW) as a JPEG with its EXIF and XMP; skipped when ``dst`` is newer."""
    src, dst = Path(src), Path(dst)
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return dst
    if src.suffix.lower() in RAW_EXTENSIONS:
        im, exif, xmp = _develop_raw(src)
    else:
        im, exif, xmp = _open_heif(src)
    exif = _fresh_exif(exif, im.width, im.height)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    kw = {"quality": quality, "exif": exif.tobytes()}
    if xmp:
        kw["xmp"] = xmp if isinstance(xmp, bytes) else str(xmp).encode()
    try:
        im.save(tmp, "JPEG", **kw)
    except TypeError:  # older Pillow without the xmp argument
        kw.pop("xmp", None)
        im.save(tmp, "JPEG", **kw)
    replace_file(tmp, dst)
    return dst


def converted_name(rel: str) -> str:
    """Name of the JPEG copy of an image (relative path, suffix replaced by ``.jpg``)."""
    p = Path(rel)
    return p.with_suffix(".jpg").as_posix()

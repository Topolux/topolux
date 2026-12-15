"""Paths COLMAP can open on Windows.

COLMAP opens files with narrow (8-bit) paths, so on Windows it cannot read a
photo whose folder or file name holds letters outside ASCII (``Çatı/İç_1.jpg``),
nor write to such a working folder. Topolux keeps the photo names as they are;
only COLMAP sees other names: links to the photos under plain names, and the
short (8.3) form of a working folder.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import unicodedata
from pathlib import Path

log = logging.getLogger(__name__)

_LETTERS = str.maketrans({"ı": "i", "İ": "I", "ş": "s", "Ş": "S", "ğ": "g", "Ğ": "G", "ç": "c", "Ç": "C",
                          "ö": "o", "Ö": "O", "ü": "u", "Ü": "U", "ß": "ss", "æ": "ae", "Æ": "AE", "ø": "o",
                          "Ø": "O", "đ": "d", "Đ": "D", "ł": "l", "Ł": "L"})


def forced() -> bool:
    return os.environ.get("TOPOLUX_ASCII_PATHS", "") == "1"


def needed(*texts) -> bool:
    """True when COLMAP on this system cannot open paths with these names."""
    if os.name != "nt" and not forced():
        return False
    return any(not str(t).isascii() for t in texts)


def plain(text: str) -> str:
    """``text`` in ASCII: letters without their marks, other characters as ``_``."""
    s = unicodedata.normalize("NFKD", text.translate(_LETTERS))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return "".join(c if c.isascii() and (c.isalnum() or c in "._-/ ") else "_" for c in s)


def plain_names(names: list[str]) -> dict[str, str]:
    """A distinct ASCII name for every name (unchanged where it is ASCII already)."""
    out, used = {}, set()
    for n in sorted(names):
        if n.isascii():
            out[n] = n
            used.add(n)
    for n in sorted(names):
        if n in out:
            continue
        p = plain(n)
        if p in used:
            stem, dot, ext = p.rpartition(".")
            tag = hashlib.sha1(n.encode()).hexdigest()[:6]
            p = f"{stem}_{tag}.{ext}" if dot else f"{p}_{tag}"
        out[n] = p
        used.add(p)
    return out


def short_path(p: Path) -> Path:
    """The Windows short (8.3) form of an existing folder when it is ASCII, else ``p``."""
    if not needed(str(p)) or os.name != "nt":
        return p
    try:
        import ctypes

        buf = ctypes.create_unicode_buffer(32768)
        n = ctypes.windll.kernel32.GetShortPathNameW(str(p), buf, len(buf))
        if n and buf.value.isascii():
            return Path(buf.value)
    except Exception:  # noqa: BLE001
        pass
    log.warning("COLMAP may not open the folder %s (letters outside ASCII); a folder with a plain name avoids "
                "this", p)
    return p


def link_photos(image_dir: Path, names: dict[str, str], out: Path) -> Path:
    """Links (or copies) of the photos under their ASCII names in ``out``; returns ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    for real, alias in names.items():
        src, dst = Path(image_dir) / real, out / alias
        if dst.exists():
            if dst.stat().st_size == src.stat().st_size:
                continue
            dst.unlink()
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
        except OSError:
            try:
                os.symlink(src.resolve(), dst)
            except OSError:
                shutil.copy2(src, dst)
    return out

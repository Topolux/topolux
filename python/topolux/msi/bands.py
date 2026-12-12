"""Band names, XMP metadata and grouping of band images into captures."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_XMP_START, _XMP_END = b"<x:xmpmeta", b"</x:xmpmeta>"
_ATTR = re.compile(r'(\w+):(\w+)\s*=\s*"([^"]*)"')
_ELEM = re.compile(r"<(\w+):(\w+)>([^<]*)</\1:\2>")
_SEQ = re.compile(r"<(\w+):(\w+)>\s*<rdf:(?:Seq|Bag)>(.*?)</rdf:(?:Seq|Bag)>\s*</\1:\2>", re.S)
_LI = re.compile(r"<rdf:li>([^<]*)</rdf:li>")

CANONICAL = {
    "blue": "Blue", "b": "Blue", "green": "Green", "g": "Green", "red": "Red", "r": "Red",
    "rededge": "RedEdge", "re": "RedEdge", "red edge": "RedEdge", "red-edge": "RedEdge",
    "nir": "NIR", "near infrared": "NIR", "nearinfrared": "NIR", "nearir": "NIR",
    "panchro": "Panchro", "pan": "Panchro", "lwir": "LWIR", "thermal": "LWIR",
}
# file name suffixes when the XMP has no band name
DJI_SUFFIX = {"MS_G": "Green", "MS_R": "Red", "MS_RE": "RedEdge", "MS_NIR": "NIR", "MS_B": "Blue"}
MICASENSE_ORDER = ["Blue", "Green", "Red", "NIR", "RedEdge", "LWIR"]  # IMG_xxxx_1 .. _6
_SUFFIX = re.compile(r"^(?P<base>.+?)_(?P<band>MS_(?:G|R|RE|NIR|B)|\d)$", re.I)


def canonical_band(name: str) -> str:
    key = name.strip().lower().replace("_", " ")
    return CANONICAL.get(key, CANONICAL.get(key.replace(" ", ""), name.strip()))


def read_xmp(path, limit: int = 1 << 20) -> dict:
    """XMP properties of an image as ``{"Prefix:Name": value}``; lists for rdf sequences."""
    with open(path, "rb") as fh:
        data = fh.read(limit)
        i = data.find(_XMP_START)
        if i < 0 or data.find(_XMP_END, i) < 0:
            data += fh.read()  # XMP after the first megabyte (rare)
    i = data.find(_XMP_START)
    j = data.find(_XMP_END, i)
    if i < 0 or j < 0:
        return {}
    text = data[i:j].decode("utf-8", "ignore")
    out: dict = {}
    for m in _SEQ.finditer(text):
        out[f"{m.group(1)}:{m.group(2)}"] = [v.strip() for v in _LI.findall(m.group(3))]
    for m in _ELEM.finditer(text):
        out.setdefault(f"{m.group(1)}:{m.group(2)}", m.group(3).strip())
    for m in _ATTR.finditer(text):
        if m.group(1) not in ("xmlns", "rdf", "x"):
            out.setdefault(f"{m.group(1)}:{m.group(2)}", m.group(3).strip())
    return out


def xmp_get(xmp: dict, *names, default=None):
    """First value of ``names``, matched with or without the namespace prefix."""
    for n in names:
        if n in xmp:
            return xmp[n]
    bare = {k.split(":", 1)[-1]: v for k, v in xmp.items()}
    for n in names:
        if n.split(":", 1)[-1] in bare:
            return bare[n.split(":", 1)[-1]]
    return default


def split_name(path: Path) -> tuple[str, str | None]:
    """(capture base, band suffix) of a band image file name."""
    m = _SUFFIX.match(Path(path).stem)
    if not m:
        return Path(path).stem, None
    return m.group("base"), m.group("band")


def band_of(path: Path, xmp: dict | None = None) -> str | None:
    """Band name of an image from its XMP, else from its file name; None for other images."""
    xmp = read_xmp(path) if xmp is None else xmp
    name = xmp_get(xmp, "Camera:BandName", "drone-dji:BandName")
    if name:
        return canonical_band(name)
    _, suffix = split_name(path)
    if suffix is None:
        return None
    if suffix.upper() in DJI_SUFFIX:
        return DJI_SUFFIX[suffix.upper()]
    k = int(suffix) - 1
    return MICASENSE_ORDER[k] if 0 <= k < len(MICASENSE_ORDER) else f"Band{suffix}"


@dataclass
class Capture:
    """Band images of one exposure."""

    key: str  # folder/base, e.g. "0000SET/000/IMG_0001"
    files: dict[str, Path] = field(default_factory=dict)  # band -> file
    xmp: dict[str, dict] = field(default_factory=dict)  # band -> XMP

    def bands(self) -> list[str]:
        return list(self.files)


def group_captures(paths, root: Path | None = None) -> dict[str, Capture]:
    """Group band images into captures; images without a band are left out."""
    caps: dict[str, Capture] = {}
    for p in sorted(Path(x) for x in paths):
        xmp = read_xmp(p)
        band = band_of(p, xmp)
        if band is None:
            continue
        base, _ = split_name(p)
        folder = p.parent.relative_to(root).as_posix() if root is not None else p.parent.as_posix()
        key = f"{folder}/{base}" if folder not in ("", ".") else base
        cap = caps.setdefault(key, Capture(key))
        cap.files[band] = p
        cap.xmp[band] = xmp
    return caps


def pick_reference(captures: dict[str, Capture], wanted: str = "auto") -> str:
    """Band used for Structure from Motion: ``wanted``, else Green, NIR or the first common band."""
    common = None
    for c in captures.values():
        common = set(c.files) if common is None else common & set(c.files)
    common = common or set()
    if wanted != "auto":
        w = canonical_band(wanted)
        if w not in common:
            raise ValueError(f"reference band {wanted!r} is not in every capture; bands: {sorted(common)}")
        return w
    for b in ("Green", "NIR", "Red", "RedEdge", "Blue"):
        if b in common:
            return b
    if not common:
        raise ValueError("the band images do not share a band")
    return sorted(common)[0]

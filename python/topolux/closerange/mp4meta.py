"""Metadata tags of MP4 and QuickTime (MOV) videos, read without decoding.

Phones store the camera make, model, 35 mm focal length and location in
the ``moov`` box: iPhones as ``com.apple.quicktime.*`` keys (``meta`` /
``keys`` / ``ilst``), Android phones as ``com.android.*`` keys and a
``©xyz`` location in ``udta``. Only these boxes are read, so large videos
cost a few small reads.
"""

from __future__ import annotations

import re
import struct
from pathlib import Path

_CONTAINERS = {b"moov", b"udta", b"trak", b"mdia", b"minf"}
_UDTA_NAMES = {b"\xa9mak": "make", b"\xa9mod": "model", b"\xa9xyz": "location", b"\xa9day": "date",
               b"\xa9swr": "software"}


def _boxes(buf: bytes, start: int = 0, end: int | None = None):
    """(type, payload start, payload end) of the boxes in ``buf[start:end]``."""
    end = len(buf) if end is None else end
    pos = start
    while pos + 8 <= end:
        size, kind = struct.unpack(">I4s", buf[pos:pos + 8])
        head = 8
        if size == 1:
            if pos + 16 > end:
                return
            size = struct.unpack(">Q", buf[pos + 8:pos + 16])[0]
            head = 16
        elif size == 0:
            size = end - pos
        if size < head or pos + size > end:
            return
        yield kind, pos + head, pos + size
        pos += size


def _moov(path: Path, limit: int = 64 << 20) -> bytes | None:
    """Bytes of the ``moov`` box, found by walking the top-level boxes of the file."""
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        total = fh.tell()
        pos = 0
        while pos + 8 <= total:
            fh.seek(pos)
            head = fh.read(16)
            if len(head) < 8:
                return None
            size, kind = struct.unpack(">I4s", head[:8])
            if size == 1 and len(head) == 16:
                size = struct.unpack(">Q", head[8:16])[0]
            elif size == 0:
                size = total - pos
            if size < 8:
                return None
            if kind == b"moov":
                if size > limit:
                    return None
                fh.seek(pos)
                return fh.read(size)
            pos += size
    return None


def _data_value(buf: bytes, start: int, end: int):
    for kind, a, b in _boxes(buf, start, end):
        if kind != b"data" or b - a < 8:
            continue
        typ = struct.unpack(">I", buf[a:a + 4])[0] & 0xFFFFFF
        raw = buf[a + 8:b]
        if typ == 1:
            return raw.decode("utf-8", "replace").strip("\x00")
        if typ == 23 and len(raw) == 4:
            return repr(struct.unpack(">f", raw)[0])
        if typ == 24 and len(raw) == 8:
            return repr(struct.unpack(">d", raw)[0])
        if typ in (21, 22) and 1 <= len(raw) <= 8:
            return str(int.from_bytes(raw, "big", signed=typ == 21))
        return None
    return None


def _meta(buf: bytes, start: int, end: int, tags: dict[str, str]) -> None:
    # QuickTime's meta has no version/flags field; the MP4 one has four bytes of it.
    if end - start >= 12 and buf[start:start + 4] == b"\x00\x00\x00\x00" and buf[start + 8:start + 12] in (
            b"hdlr", b"keys", b"ilst"):
        start += 4
    keys: list[str] = []
    ilst = None
    for kind, a, b in _boxes(buf, start, end):
        if kind == b"keys" and b - a >= 8:
            n = struct.unpack(">I", buf[a + 4:a + 8])[0]
            pos = a + 8
            for _ in range(n):
                if pos + 8 > b:
                    break
                size = struct.unpack(">I", buf[pos:pos + 4])[0]
                if size < 8:
                    break
                keys.append(buf[pos + 8:pos + size].decode("utf-8", "replace"))
                pos += size
        elif kind == b"ilst":
            ilst = (a, b)
    if ilst is None:
        return
    for kind, a, b in _boxes(buf, *ilst):
        idx = struct.unpack(">I", kind)[0]
        if keys and 1 <= idx <= len(keys):
            name = keys[idx - 1]
        elif kind in _UDTA_NAMES:
            name = _UDTA_NAMES[kind]
        else:
            continue
        v = _data_value(buf, a, b)
        if v is not None:
            tags.setdefault(name.lower(), v)


def _walk(buf: bytes, start: int, end: int, tags: dict[str, str]) -> None:
    for kind, a, b in _boxes(buf, start, end):
        if kind == b"meta":
            _meta(buf, a, b, tags)
        elif kind in _UDTA_NAMES and b - a >= 4:
            # QuickTime user data text: 2-byte length, 2-byte language, text
            n = struct.unpack(">H", buf[a:a + 2])[0]
            txt = buf[a + 4:a + 4 + n] if 0 < n <= b - a - 4 else buf[a:b]
            tags.setdefault(_UDTA_NAMES[kind], txt.decode("utf-8", "replace").strip("\x00 "))
        elif kind == b"loci" and "location" not in tags:
            loc = _loci(buf[a:b])
            if loc:
                tags["location"] = loc
        elif kind in _CONTAINERS:
            _walk(buf, a, b, tags)


def _loci(raw: bytes) -> str | None:
    """3GPP location box: version, language, name, role, then 16.16 fixed longitude, latitude, altitude."""
    end = raw.find(b"\x00", 6)
    if end < 0 or end + 13 > len(raw):
        return None
    lon, lat, alt = struct.unpack(">iii", raw[end + 2:end + 14])
    return f"{lat / 65536:+.6f}{lon / 65536:+.6f}{alt / 65536:+.3f}/"


def read_tags(path: str | Path) -> dict[str, str]:
    """Metadata tags of an MP4 or MOV file (lower-case keys); empty for other files."""
    try:
        moov = _moov(Path(path))
    except OSError:
        return {}
    if not moov:
        return {}
    tags: dict[str, str] = {}
    _walk(moov, 8, len(moov), tags)
    return tags


_ISO6709 = re.compile(r"([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)?")


def parse_iso6709(text: str) -> tuple[float, float, float | None] | None:
    """(lat, lon, height or None) from an ISO 6709 string such as ``+41.0082+028.9784+045.000/``."""
    m = _ISO6709.match(text.strip())
    if not m:
        return None
    lat, lon = float(m.group(1)), float(m.group(2))
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return lat, lon, float(m.group(3)) if m.group(3) else None

"""Interface language (English and Turkish), without any Qt import.

Texts are written in English in the code and wrapped in :func:`tr`; the
Turkish texts live in :mod:`topolux.gui.lang_tr`. A text with no
translation shows in English.
"""

from __future__ import annotations

import locale
import os
import sys

LANGUAGES = {"en": "English", "tr": "Türkçe"}
_current = "en"


def _windows_turkish() -> bool:
    """True when the Windows display language or the regional format is Turkish."""
    try:
        import ctypes

        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        ids = (k32.GetUserDefaultUILanguage(), k32.GetUserDefaultLangID())
    except Exception:  # noqa: BLE001
        return False
    return any((i & 0x3FF) == 0x1F for i in ids)  # LANG_TURKISH


def system_language(platform: str | None = None) -> str:
    """``"tr"`` on a Turkish system, otherwise ``"en"``; ``TOPOLUX_LANG`` overrides it."""
    v = os.environ.get("TOPOLUX_LANG", "")
    if v:
        return "tr" if v.lower().startswith("tr") else "en"
    if (platform or sys.platform) == "win32":
        # LANG and LC_* on Windows usually come from Git or MSYS tools, not from the system,
        # and the C runtime locale follows the regional format only; ask Windows instead
        if _windows_turkish():
            return "tr"
        try:
            loc = locale.getlocale()[0] or ""
        except ValueError:
            loc = ""
        return "tr" if loc.lower().startswith(("tr", "turkish")) else "en"
    for var in ("LC_ALL", "LC_MESSAGES", "LANG"):
        v = os.environ.get(var, "")
        if v and v not in ("C", "POSIX", "C.UTF-8"):
            return "tr" if v.lower().startswith("tr") else "en"
    try:
        loc = locale.getlocale()[0] or ""
    except ValueError:
        loc = ""
    return "tr" if loc.lower().startswith(("tr", "turkish")) else "en"


def set_language(code: str | None) -> str:
    global _current
    code = (code or "auto").lower()
    _current = system_language() if code == "auto" else (code if code in LANGUAGES else "en")
    return _current


def language() -> str:
    return _current


def tr(text: str, **kw) -> str:
    """``text`` in the current language; ``{name}`` fields are filled from ``kw``."""
    if _current == "tr":
        from topolux.gui.lang_tr import TR

        text = TR.get(text, text)
    return text.format(**kw) if kw else text


def number(value: float, digits: int = 0) -> str:
    """A number with thousands grouping in the style of the language (decimal point in both)."""
    s = f"{value:,.{digits}f}"
    return s.replace(",", " ") if _current == "tr" else s


def duration(seconds: float | None) -> str:
    if seconds is None:
        return ""
    s = int(round(seconds))
    if s < 60:
        return tr("{n} s", n=s)
    m, s = divmod(s, 60)
    if m < 60:
        return tr("{m} min {s} s", m=m, s=s)
    h, m = divmod(m, 60)
    return tr("{h} h {m} min", h=h, m=m)

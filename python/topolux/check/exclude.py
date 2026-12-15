"""Leave photos out of a project: edits ``[project] exclude`` in ``topolux.toml``.

The file is changed as text, so the user's comments and layout stay as they
are; only the ``exclude`` list is written (or added under ``[project]``).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_SECTION = re.compile(r"^\s*\[([^\]]+)\]\s*(#.*)?$", re.M)
_EXCLUDE = re.compile(r"^[ \t]*exclude[ \t]*=[ \t]*\[.*?\][^\n]*\n?", re.M | re.S)


def _format(names: list[str]) -> str:
    if not names:
        return "exclude = []\n"
    if len(names) <= 3:
        return "exclude = [" + ", ".join(json.dumps(n) for n in names) + "]\n"
    return "exclude = [\n" + "".join(f"    {json.dumps(n)},\n" for n in names) + "]\n"


def set_excluded_text(text: str, names) -> str:
    """``text`` (a topolux.toml) with ``[project] exclude`` set to ``names``."""
    from topolux.core.config import tomllib

    names = sorted(dict.fromkeys(str(n).replace("\\", "/") for n in names))
    line = _format(names)
    sections = list(_SECTION.finditer(text))
    start = end = None
    for k, m in enumerate(sections):
        if m.group(1).strip() == "project":
            start = m.end() + 1 if m.end() < len(text) else m.end()
            end = sections[k + 1].start() if k + 1 < len(sections) else len(text)
            break
    if start is None:
        out = (text.rstrip("\n") + "\n\n" if text.strip() else "") + "[project]\n" + line
    else:
        body = text[start:end]
        m = _EXCLUDE.search(body)
        if m:
            body = body[:m.start()] + line + body[m.end():]
        else:  # after the section's last line
            stripped = body.rstrip("\n")
            cut = len(stripped) + 1 if stripped else 0
            body = stripped + ("\n" if stripped else "") + line + body[cut:]
        out = text[:start] + body + text[end:]
    data = tomllib.loads(out)  # never write a file that no longer reads
    if sorted(data.get("project", {}).get("exclude", [])) != names:
        raise ValueError("could not set [project] exclude in the project file")
    return out


def set_excluded(config_path, names) -> Path:
    """Write ``names`` (photo names relative to the image folder) as the project's left-out photos."""
    path = Path(config_path)
    if path.is_dir():
        path = path / "topolux.toml"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    path.write_text(set_excluded_text(text, names), encoding="utf-8")
    return path

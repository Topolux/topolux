"""Helper programs start without a console window on Windows, and the interface language follows the system."""

import ast
import subprocess
import sys
from pathlib import Path

from topolux.core import proc

PKG = Path(__file__).resolve().parents[1] / "python" / "topolux"


def test_hidden_window_only_on_windows():
    assert proc.hidden_window("linux") == {}
    assert proc.hidden_window("darwin") == {}
    kw = proc.hidden_window("win32")
    assert kw["creationflags"] & 0x08000000  # CREATE_NO_WINDOW
    if sys.platform == "win32":
        assert kw["startupinfo"].wShowWindow == 0


def test_run_and_popen_pass_the_flag(monkeypatch):
    seen = []
    monkeypatch.setattr(proc.sys, "platform", "win32")
    monkeypatch.setattr(proc.subprocess, "run", lambda args, **kw: seen.append(("run", kw)))
    monkeypatch.setattr(proc.subprocess, "Popen", lambda args, **kw: seen.append(("popen", kw)))
    proc.run(["colmap", "-h"], capture_output=True)
    proc.popen(["colmap", "mapper"], creationflags=0x200)
    assert seen[0][1]["creationflags"] & 0x08000000 and seen[0][1]["capture_output"]
    assert seen[1][1]["creationflags"] == 0x08000000 | 0x200  # flags of the caller are kept


def test_runs_a_program():
    out = proc.run([sys.executable, "-c", "print('ok')"], capture_output=True, text=True)
    assert out.stdout.strip() == "ok"
    p = proc.popen([sys.executable, "-c", "print('ok')"], stdout=subprocess.PIPE, text=True)
    assert p.communicate()[0].strip() == "ok"


def test_no_direct_subprocess_calls():
    """Every program Topolux starts goes through topolux.core.proc."""
    bad = []
    for f in PKG.rglob("*.py"):
        if f.name == "proc.py" and f.parent.name == "core":
            continue
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
                    and node.value.id in ("subprocess", "os") \
                    and node.attr in ("run", "Popen", "call", "check_call", "check_output", "system", "startfile"):
                bad.append(f"{f.relative_to(PKG)}:{node.lineno} {node.value.id}.{node.attr}")
    assert not bad, bad


def test_system_language(monkeypatch):
    from topolux.gui import i18n

    for var in ("TOPOLUX_LANG", "LC_ALL", "LC_MESSAGES"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LANG", "tr_TR.UTF-8")
    assert i18n.system_language("linux") == "tr"
    monkeypatch.setenv("TOPOLUX_LANG", "en")
    assert i18n.system_language("linux") == "en"
    monkeypatch.delenv("TOPOLUX_LANG")
    # on Windows LANG from Git or MSYS is ignored; Windows itself decides
    monkeypatch.setenv("LANG", "en_US.UTF-8")
    monkeypatch.setattr(i18n, "_windows_turkish", lambda: True)
    assert i18n.system_language("win32") == "tr"
    monkeypatch.setattr(i18n, "_windows_turkish", lambda: False)
    monkeypatch.setattr(i18n.locale, "getlocale", lambda: ("Turkish_Türkiye", "1254"))
    assert i18n.system_language("win32") == "tr"
    monkeypatch.setattr(i18n.locale, "getlocale", lambda: ("English_United States", "1252"))
    assert i18n.system_language("win32") == "en"

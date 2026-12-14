"""Download PRIDE PPP-AR, ready to run, into the Topolux data folder.

PRIDE PPP-AR (GNSS Research Center, Wuhan University) is GPL-3.0. Topolux
builds it unchanged from its published source for Linux, macOS and Windows
(``.github/workflows/gnss-tools.yml``) and attaches the builds to the
Topolux releases, next to the source commit they came from. The first time
a project processes raw GNSS data, :func:`ensure_pride` downloads the build
for this computer, unpacks it under :func:`pride_home` and writes a
configuration file whose table folder points into it. PRIDE PPP-AR then
runs as a separate program; nothing of it is linked into Topolux.

The Windows build carries the Cygwin programs that ``pdp3`` (a bash script)
needs, next to the PRIDE programs in ``bin``, so it runs as
``bin\\bash.exe bin/pdp3`` without Cygwin installed.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from topolux.core import proc as procs
from topolux.sfm.install import Asset, InstallError, Opener, Progress, download
from topolux.sfm.locate import data_dir

log = logging.getLogger(__name__)

RELEASES_API = "https://api.github.com/repos/Topolux/topolux/releases?per_page=30"
_ASSET = re.compile(r"^pride-pppar-(?P<version>[\d.]+)-(?P<platform>[a-z0-9_]+-[a-z0-9_]+)\.(tar\.gz|zip)$")
_TABLE_LINE = re.compile(r"^(\s*Table directory\s*=\s*).*$", re.MULTILINE)
CONFIG_NAME = "topolux_config"

__all__ = ["InstallError", "PrideCommand", "can_download", "ensure_pride", "find_pride", "install_pride",
           "platform_tag", "pride_home", "remove_pride"]


@dataclass
class PrideCommand:
    """How to start ``pdp3``: the words before its arguments, folders to put first on the PATH and, for the
    copy that Topolux downloaded, its configuration file."""

    prefix: list[str]
    path: list[str] = field(default_factory=list)
    config: Path | None = None
    source: str = "path"  # "config", "path" or "topolux"

    def env(self) -> dict[str, str] | None:
        if not self.path:
            return None
        env = dict(os.environ)
        env["PATH"] = os.pathsep.join([*self.path, env.get("PATH", "")])
        return env


def pride_home() -> Path:
    """Folder that holds the PRIDE PPP-AR build that Topolux downloads."""
    return data_dir() / "pride"


def platform_tag() -> str | None:
    """Name of the build for this computer, or None where Topolux has none."""
    machine = platform.machine().lower()
    if sys.platform == "win32" and machine in ("amd64", "x86_64"):
        return "windows-x86_64"
    if sys.platform == "darwin" and machine in ("arm64", "aarch64"):
        return "macos-arm64"
    if sys.platform.startswith("linux") and machine in ("x86_64", "amd64"):
        return "linux-x86_64"
    return None


def can_download() -> bool:
    return platform_tag() is not None


def manual_hint() -> str:
    if can_download():
        return "run: topolux setup pride"
    return "build PRIDE PPP-AR from https://github.com/PrideLab/PRIDE-PPPAR and put pdp3 on the PATH"


def find_asset(tag: str, opener: Opener = urllib.request.urlopen) -> Asset:
    """The newest PRIDE PPP-AR build for ``tag`` on the Topolux release page."""
    req = urllib.request.Request(RELEASES_API, headers={"Accept": "application/vnd.github+json",
                                                        "User-Agent": "topolux-setup"})
    try:
        with opener(req, timeout=30) as resp:
            releases = json.loads(resp.read().decode())
    except Exception as exc:  # noqa: BLE001
        raise InstallError(f"Could not read the Topolux release list: {exc}") from exc
    for rel in releases:
        if rel.get("draft") or rel.get("prerelease"):
            continue
        for a in rel.get("assets", []):
            m = _ASSET.match(str(a.get("name", "")))
            if m and m["platform"] == tag:
                digest = a.get("digest") or ""
                sha = digest.split(":", 1)[1] if digest.startswith("sha256:") else None
                return Asset(m["version"], a["name"], a["browser_download_url"], a.get("size"), sha)
    raise InstallError(f"No Topolux release offers a PRIDE PPP-AR build for {tag}")


def _safe_members(names: list[str], root: Path, archive: str) -> None:
    root = root.resolve()
    for n in names:
        dest = (root / n).resolve()
        if dest != root and root not in dest.parents:
            raise InstallError(f"{archive} holds an unsafe path: {n}")


def unpack(archive: Path, target: Path) -> Path:
    """Unpack a PRIDE PPP-AR build into ``target``; returns its folder (the one with ``bin/pdp3``)."""
    tmp = target.with_name(target.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        if archive.name.endswith(".zip") or zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as zf:
                _safe_members(zf.namelist(), tmp, archive.name)
                zf.extractall(tmp)
        else:
            with tarfile.open(archive, "r:gz") as tf:
                members = tf.getmembers()
                _safe_members([m.name for m in members], tmp, archive.name)
                for m in members:
                    if m.issym() or m.islnk():
                        raise InstallError(f"{archive.name} holds a link: {m.name}")
                if hasattr(tarfile, "data_filter"):
                    tf.extractall(tmp, filter="data")
                else:
                    tf.extractall(tmp)
    except (zipfile.BadZipFile, tarfile.TarError) as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        raise InstallError(f"{archive.name} is not a valid archive") from exc
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if folder_in(tmp) is None:
        shutil.rmtree(tmp, ignore_errors=True)
        raise InstallError(f"{archive.name} holds no PRIDE PPP-AR (bin/pdp3)")
    shutil.rmtree(target, ignore_errors=True)
    os.replace(tmp, target)
    folder = folder_in(target)
    assert folder is not None
    if sys.platform != "win32":
        for p in (folder / "bin").iterdir():
            p.chmod(0o755)
    return folder


def folder_in(path: Path) -> Path | None:
    for root in (path, *sorted(p for p in path.iterdir() if p.is_dir())) if path.is_dir() else ():
        if (root / "bin" / "pdp3").is_file():
            return root
    return None


def _posix(path: Path) -> str:
    return str(path).replace("\\", "/")


def write_config(folder: Path) -> Path:
    """The configuration template with its table folder set to the downloaded tables."""
    template = folder / "config_template"
    text = template.read_text(errors="ignore").replace("\r\n", "\n")
    table = _posix(folder / "table")
    text, n = _TABLE_LINE.subn(lambda m: m.group(1) + table, text)
    if n == 0:
        raise InstallError(f"{template} has no 'Table directory' line")
    out = folder / CONFIG_NAME
    out.write_text(text, newline="\n")  # PRIDE's Fortran programs misread CRLF lines
    return out


def command_for(folder: Path) -> PrideCommand:
    """How to run the ``pdp3`` of a downloaded build."""
    pdp3 = folder / "bin" / "pdp3"
    if sys.platform == "win32":
        bash = folder / "bin" / "bash.exe"
        return PrideCommand([str(bash), _posix(pdp3)], [str(folder / "bin")], folder / CONFIG_NAME, "topolux")
    return PrideCommand([str(pdp3)], [str(folder / "bin")], folder / CONFIG_NAME, "topolux")


def check_runs(cmd: PrideCommand) -> str:
    """First line of ``pdp3 -H``; raises InstallError when it does not run."""
    try:
        p = procs.run([*cmd.prefix, "-H"], capture_output=True, text=True, timeout=60, env=cmd.env())
    except (OSError, subprocess.SubprocessError) as exc:
        raise InstallError(f"pdp3 does not start: {exc}") from exc
    text = ((p.stdout or "") + (p.stderr or "")).strip()
    for line in text.splitlines():
        if "usage" in line.lower():
            return line.strip()
    raise InstallError(f"pdp3 does not run (exit {p.returncode}): {text[:200]}")


def installed_record() -> dict | None:
    try:
        rec = json.loads((pride_home() / "installed.json").read_text())
    except (OSError, ValueError):
        return None
    folder = Path(rec.get("folder", ""))
    return rec if folder_in(folder) == folder and (folder / CONFIG_NAME).is_file() else None


def find_pride(executable: str | None = None) -> PrideCommand | None:
    """``pdp3`` from the project setting, the PATH or the copy that Topolux downloaded, in that order."""
    if executable and executable != "pdp3":
        p = Path(executable)
        folder = folder_in(p) if p.is_dir() else None
        if folder is not None:
            cmd = command_for(folder)
            return PrideCommand(cmd.prefix, cmd.path, None, "config")
        found = shutil.which(executable) or (executable if p.exists() else None)
        return PrideCommand([found], source="config") if found else None
    found = shutil.which("pdp3")
    if found:
        return PrideCommand([found])
    rec = installed_record()
    if rec:
        return command_for(Path(rec["folder"]))
    return None


def install_pride(progress: Progress | None = None, force: bool = False, opener: Opener = urllib.request.urlopen,
                  verify: bool = True) -> dict:
    """Download and unpack the PRIDE PPP-AR build for this computer; returns the install record."""
    tag = platform_tag()
    if tag is None:
        raise InstallError(f"Topolux has no PRIDE PPP-AR build for this computer; {manual_hint()}")
    home = pride_home()
    home.mkdir(parents=True, exist_ok=True)
    asset = find_asset(tag, opener)
    target = home / f"{asset.tag}-{tag}"
    if not force and folder_in(target) is not None:
        folder = folder_in(target)
        log.info("PRIDE PPP-AR %s is already in %s", asset.tag, folder)
    else:
        log.info("Downloading PRIDE PPP-AR %s from %s", asset.tag, asset.url)
        suffix = ".zip" if asset.name.endswith(".zip") else ".tar.gz"
        fd, name = tempfile.mkstemp(suffix=suffix, dir=home)
        os.close(fd)
        archive = Path(name)
        try:
            download(asset, archive, progress, opener)
            folder = unpack(archive, target)
        finally:
            archive.unlink(missing_ok=True)
    assert folder is not None
    config = write_config(folder)
    head = check_runs(command_for(folder)) if verify else ""
    record = {"version": asset.tag, "platform": tag, "folder": str(folder), "config": str(config),
              "url": asset.url, "installed": time.strftime("%Y-%m-%dT%H:%M:%S"), "banner": head}
    (home / "installed.json").write_text(json.dumps(record, indent=2))
    log.info("PRIDE PPP-AR is ready: %s", folder)
    return record


def should_download() -> bool:
    if os.environ.get("TOPOLUX_NO_DOWNLOAD", "").strip() not in ("", "0"):
        return False
    return can_download()


def ensure_pride(executable: str | None = None, progress: Progress | None = None) -> PrideCommand | None:
    """:func:`find_pride`, downloading PRIDE PPP-AR first when none is found and downloads are allowed."""
    cmd = find_pride(executable)
    if cmd is not None or (executable and executable != "pdp3") or not should_download():
        return cmd
    install_pride(progress=progress)
    return find_pride(executable)


def remove_pride() -> bool:
    home = pride_home()
    if not home.exists():
        return False
    shutil.rmtree(home)
    return True

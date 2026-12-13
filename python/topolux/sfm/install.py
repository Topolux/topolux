"""Download the official COLMAP build for Windows into the Topolux data folder.

COLMAP publishes ready-made Windows builds on its GitHub release page: one
with CUDA (fast GPU feature matching and dense matching on NVIDIA cards)
and one without. :func:`install_colmap` picks the right one for this
computer, checks the download, unpacks it under
:func:`~topolux.sfm.locate.colmap_home` and records where the program is,
so :func:`~topolux.sfm.locate.find_colmap` finds it from then on.

On Linux and macOS COLMAP comes from the system package manager; until it
is installed Topolux runs SfM through pycolmap.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from topolux.core import proc as procs
from topolux.sfm.locate import colmap_home, exe_in

log = logging.getLogger(__name__)

RELEASES_API = "https://api.github.com/repos/colmap/colmap/releases?per_page=30"
DOWNLOAD_URL = "https://github.com/colmap/colmap/releases/download/{tag}/{asset}"
FALLBACK_TAG = "4.2.1"  # used when the GitHub API cannot be reached
ASSETS = {"cuda": "colmap-x64-windows-cuda.zip", "nocuda": "colmap-x64-windows-nocuda.zip"}
_VERSION_TAG = re.compile(r"^v?\d+\.\d+(\.\d+)?$")
_CHUNK = 1 << 20

Progress = Callable[[int, int | None], None]  # (bytes done, bytes in total or None)
Opener = Callable[..., object]


class InstallError(RuntimeError):
    pass


@dataclass
class Asset:
    tag: str
    name: str
    url: str
    size: int | None = None
    sha256: str | None = None


def can_download() -> bool:
    """True where an official COLMAP build exists for download (64-bit Windows)."""
    return sys.platform == "win32" and platform.machine().lower() in ("amd64", "x86_64")


def manual_hint() -> str:
    """How to install COLMAP on this system by hand."""
    if sys.platform == "win32":
        return "run: topolux setup colmap"
    if sys.platform == "darwin":
        return "install it with Homebrew: brew install colmap"
    return "install it with your package manager (for example: sudo apt install colmap) or conda-forge"


def pick_variant(cuda: bool | None) -> str:
    if cuda is None:
        from topolux.sfm.colmap import nvidia_gpu_count

        cuda = nvidia_gpu_count() > 0
    return "cuda" if cuda else "nocuda"


def find_asset(variant: str, version: str | None = None, opener: Opener = urllib.request.urlopen) -> Asset:
    """The release asset to download: the newest COLMAP release, or ``version``."""
    name = ASSETS[variant]
    try:
        req = urllib.request.Request(RELEASES_API, headers={"Accept": "application/vnd.github+json",
                                                            "User-Agent": "topolux-setup"})
        with opener(req, timeout=30) as resp:
            releases = json.loads(resp.read().decode())
    except Exception as exc:  # noqa: BLE001 - fall back to a known release
        log.warning("Could not read the COLMAP release list (%s); using COLMAP %s", exc, version or FALLBACK_TAG)
        tag = version or FALLBACK_TAG
        return Asset(tag, name, DOWNLOAD_URL.format(tag=tag, asset=name))
    for rel in releases:
        tag = str(rel.get("tag_name", ""))
        if rel.get("draft") or rel.get("prerelease") or not _VERSION_TAG.match(tag):
            continue  # skip test builds and the model and dataset releases
        if version and tag.lstrip("v") != version.lstrip("v"):
            continue
        for a in rel.get("assets", []):
            if a.get("name") == name:
                digest = a.get("digest") or ""
                sha = digest.split(":", 1)[1] if digest.startswith("sha256:") else None
                return Asset(tag, name, a["browser_download_url"], a.get("size"), sha)
    raise InstallError(f"No COLMAP release{' ' + version if version else ''} offers {name}")


def download(asset: Asset, dest: Path, progress: Progress | None = None,
             opener: Opener = urllib.request.urlopen) -> Path:
    """Download ``asset`` to ``dest`` and check its size and SHA-256 when GitHub gives them."""
    req = urllib.request.Request(asset.url, headers={"User-Agent": "topolux-setup"})
    h = hashlib.sha256()
    done = 0
    try:
        with opener(req, timeout=60) as resp, open(dest, "wb") as fh:
            total = asset.size or _length(resp)
            if progress:
                progress(0, total)
            while True:
                chunk = resp.read(_CHUNK)
                if not chunk:
                    break
                fh.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
    except InstallError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise InstallError(f"Downloading {asset.url} failed: {exc}") from exc
    if asset.size and done != asset.size:
        raise InstallError(f"Download of {asset.name} is incomplete ({done} of {asset.size} bytes)")
    if asset.sha256 and h.hexdigest() != asset.sha256.lower():
        raise InstallError(f"Download of {asset.name} does not match its published SHA-256")
    return dest


def _length(resp) -> int | None:
    try:
        n = resp.headers.get("Content-Length")
        return int(n) if n else None
    except (AttributeError, TypeError, ValueError):
        return None


def unpack(archive: Path, target: Path) -> Path:
    """Unpack a COLMAP zip into ``target``; returns the COLMAP program inside it."""
    tmp = target.with_name(target.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        with zipfile.ZipFile(archive) as zf:
            root = tmp.resolve()
            for member in zf.infolist():
                dest = (tmp / member.filename).resolve()
                if root != dest and root not in dest.parents:
                    raise InstallError(f"{archive.name} holds an unsafe path: {member.filename}")
            zf.extractall(tmp)
    except zipfile.BadZipFile as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        raise InstallError(f"{archive.name} is not a valid zip file") from exc
    if exe_in(tmp) is None:
        shutil.rmtree(tmp, ignore_errors=True)
        raise InstallError(f"{archive.name} holds no COLMAP program")
    shutil.rmtree(target, ignore_errors=True)
    os.replace(tmp, target)
    exe = exe_in(target)
    assert exe is not None
    return exe


def check_runs(exe: Path) -> str:
    """First line of ``colmap -h``; raises InstallError when the program does not start."""
    try:
        p = procs.run([str(exe), "-h"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        raise InstallError(f"{exe} does not start: {exc}") from exc
    text = ((p.stdout or "") + (p.stderr or "")).strip()
    if not text:
        raise InstallError(f"{exe} does not start (exit {p.returncode})")
    return text.splitlines()[0]


def install_colmap(cuda: bool | None = None, version: str | None = None, progress: Progress | None = None,
                   force: bool = False, opener: Opener = urllib.request.urlopen, verify: bool = True) -> dict:
    """Download and unpack the official COLMAP build; returns the install record.

    ``cuda=None`` picks the CUDA build when an NVIDIA GPU is present.
    """
    if not can_download():
        raise InstallError(f"Topolux downloads COLMAP only on 64-bit Windows; here, {manual_hint()}")
    variant = pick_variant(cuda)
    home = colmap_home()
    home.mkdir(parents=True, exist_ok=True)
    asset = find_asset(variant, version, opener)
    target = home / f"{asset.tag.lstrip('v')}-{variant}"
    record_path = home / "installed.json"
    if not force and exe_in(target) is not None:
        exe = exe_in(target)
        log.info("COLMAP %s (%s) is already in %s", asset.tag, variant, target)
    else:
        log.info("Downloading COLMAP %s (%s) from %s", asset.tag, variant, asset.url)
        fd, name = tempfile.mkstemp(suffix=".zip", dir=home)
        os.close(fd)
        archive = Path(name)
        try:
            download(asset, archive, progress, opener)
            exe = unpack(archive, target)
        finally:
            archive.unlink(missing_ok=True)
    head = check_runs(exe) if verify else ""
    record = {"version": asset.tag.lstrip("v"), "variant": variant, "exe": str(exe), "folder": str(target),
              "url": asset.url, "installed": time.strftime("%Y-%m-%dT%H:%M:%S"), "banner": head}
    record_path.write_text(json.dumps(record, indent=2))
    log.info("COLMAP is ready: %s", exe)
    return record


def remove_colmap() -> bool:
    """Delete every COLMAP build that Topolux downloaded; True when there was one."""
    home = colmap_home()
    if not home.exists():
        return False
    shutil.rmtree(home)
    return True

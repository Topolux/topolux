"""The Python that Topolux installs for Gaussian splatting (PyTorch with CUDA and gsplat).

PyTorch and gsplat are several gigabytes, so they do not ship with Topolux.
The first time a project trains Gaussian splats, :func:`ensure_runtime`
puts a separate Python with them into the Topolux data folder:

1. a standalone CPython build (python-build-standalone, the builds that uv
   uses), checked against the SHA-256 that GitHub publishes for it;
2. PyTorch with CUDA from the PyTorch package index and gsplat's prebuilt
   CUDA build from gsplat's package index, installed with that Python's pip.

The training then runs there as a separate process
(:mod:`topolux.splat.gsplat_train`). gsplat needs an NVIDIA GPU, so this is
offered on 64-bit Windows and Linux with an NVIDIA driver that supports
CUDA 12.4. ``topolux setup splat`` does the same ahead of time.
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
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from topolux.core import proc as procs
from topolux.sfm.install import Asset, InstallError, Opener, Progress, download
from topolux.sfm.locate import data_dir

log = logging.getLogger(__name__)

PY_RELEASE = "20260924"
PY_VERSION = "3.10.21"  # gsplat publishes its prebuilt CUDA wheels for CPython 3.10
PY_ASSETS = {
    "windows-x86_64": "cpython-{v}+{r}-x86_64-pc-windows-msvc-install_only.tar.gz",
    "linux-x86_64": "cpython-{v}+{r}-x86_64-unknown-linux-gnu-install_only.tar.gz",
}
PY_API = "https://api.github.com/repos/astral-sh/python-build-standalone/releases/tags/{r}"
PY_URL = "https://github.com/astral-sh/python-build-standalone/releases/download/{r}/{name}"
TORCH = "2.4.1"
CUDA = "cu124"
GSPLAT = "1.5.3"
TORCH_INDEX = f"https://download.pytorch.org/whl/{CUDA}"
GSPLAT_INDEX = f"https://docs.gsplat.studio/whl/pt24{CUDA}"
PYPI = "https://pypi.org/simple"
# packaging is imported by gsplat's CUDA loader but missing from its requirements
PACKAGES = (f"torch=={TORCH}+{CUDA}", f"gsplat=={GSPLAT}+pt24{CUDA}", "numpy", "packaging")
RUNTIME = f"py{PY_VERSION}-torch{TORCH}{CUDA}-gsplat{GSPLAT}"
# CUDA 12.x programs run on drivers from these versions on (NVIDIA's minor version compatibility)
MIN_DRIVER = {"windows-x86_64": (527, 41), "linux-x86_64": (525, 60, 13)}
NEEDED_GB = 8  # download and unpacked packages, with room to spare
SIZE_NOTE = "about 3 GB to download, 6 GB on disk"

Status = Callable[[str], None]


@dataclass
class Runtime:
    python: Path
    record: dict

    def describe(self) -> str:
        r = self.record
        return f"PyTorch {r.get('torch', '?')} (CUDA {r.get('cuda', '?')}), gsplat {r.get('gsplat', '?')}"


def splat_home() -> Path:
    """Folder that holds the splatting Python."""
    return data_dir() / "splat"


def platform_tag() -> str | None:
    machine = platform.machine().lower()
    if machine not in ("amd64", "x86_64"):
        return None
    if sys.platform == "win32":
        return "windows-x86_64"
    if sys.platform.startswith("linux"):
        return "linux-x86_64"
    return None


def manual_hint() -> str:
    if sys.platform == "darwin":
        return "gsplat needs an NVIDIA GPU, which Macs do not have"
    return "pip install torch gsplat (see https://docs.gsplat.studio) into the Python that runs Topolux"


# -- GPU -----------------------------------------------------------------------------------------------------


def _nvidia_smi() -> str | None:
    exe = shutil.which("nvidia-smi")
    if exe:
        return exe
    if sys.platform == "win32":
        for d in (os.environ.get("SystemRoot", r"C:\Windows") + r"\System32",
                  os.environ.get("ProgramFiles", r"C:\Program Files") + r"\NVIDIA Corporation\NVSMI"):
            p = Path(d) / "nvidia-smi.exe"
            if p.is_file():
                return str(p)
    return None


def gpus(run=None) -> list[tuple[str, str, int]]:
    """NVIDIA GPUs as (name, driver version, memory in MB); empty without a driver."""
    exe = _nvidia_smi()
    if not exe:
        return []
    run = run or procs.run
    try:
        out = run([exe, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
                  capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    for line in (out or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0]:
            try:
                found.append((parts[0], parts[1], int(float(parts[2]))))
            except ValueError:
                found.append((parts[0], parts[1], 0))
    return found


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", text))


def check_gpu(tag: str | None = None, found: list[tuple[str, str, int]] | None = None) -> str:
    """The GPU that splatting will use; raises InstallError when there is none or its driver is too old."""
    if os.environ.get("TOPOLUX_SPLAT_SKIP_GPU_CHECK", "").strip() not in ("", "0"):
        return "GPU check skipped"
    tag = tag or platform_tag()
    found = gpus() if found is None else found
    if not found:
        raise InstallError("Gaussian splatting needs an NVIDIA GPU with its driver, and none was found")
    name, driver, mem = found[0]
    need = MIN_DRIVER.get(tag or "", (0,))
    if _version(driver) < need:
        raise InstallError(f"Gaussian splatting needs NVIDIA driver {'.'.join(map(str, need))} or newer; "
                           f"{name} has {driver}. Update the driver from nvidia.com and try again")
    return f"{name} ({mem / 1024:.0f} GB, driver {driver})" if mem else f"{name} (driver {driver})"


# -- finding ---------------------------------------------------------------------------------------------------


def python_in(folder: Path) -> Path | None:
    for rel in ("python/python.exe", "python/bin/python3", "python.exe", "bin/python3"):
        p = Path(folder) / rel
        if p.is_file():
            return p
    return None


def installed_record() -> dict | None:
    """The record that :func:`install_runtime` wrote, if it is for this Topolux and its Python still exists."""
    f = splat_home() / "installed.json"
    try:
        rec = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    if rec.get("runtime") != RUNTIME or python_in(Path(rec.get("folder", ""))) is None:
        return None
    return rec


def find_runtime() -> Runtime | None:
    rec = installed_record()
    if rec is None:
        return None
    py = python_in(Path(rec["folder"]))
    assert py is not None
    return Runtime(py, rec)


def trainer_script() -> Path:
    """The training script that runs in the splatting Python (also inside the desktop bundle)."""
    here = Path(__file__).resolve().parent
    cands = [here / "gsplat_train.py"]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cands.append(Path(meipass) / "topolux" / "splat" / "gsplat_train.py")
    for c in cands:
        if c.is_file():
            return c
    raise InstallError("Topolux's splatting trainer script (gsplat_train.py) is missing from this installation")


# -- installing ------------------------------------------------------------------------------------------------


def python_asset(tag: str, opener: Opener = urllib.request.urlopen) -> Asset:
    """The standalone Python build for ``tag``, with the SHA-256 that GitHub publishes when it can be read."""
    name = PY_ASSETS[tag].format(v=PY_VERSION, r=PY_RELEASE)
    url = PY_URL.format(r=PY_RELEASE, name=name)
    try:
        req = urllib.request.Request(PY_API.format(r=PY_RELEASE), headers={"User-Agent": "topolux-setup",
                                                                         "Accept": "application/vnd.github+json"})
        with opener(req, timeout=30) as resp:
            rel = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        log.warning("cannot read the Python release from GitHub (%s); downloading without its checksum", exc)
        return Asset(PY_RELEASE, name, url)
    for a in rel.get("assets", []):
        if a.get("name") == name:
            digest = a.get("digest") or ""
            sha = digest.split(":", 1)[1] if digest.startswith("sha256:") else None
            return Asset(PY_RELEASE, name, a.get("browser_download_url") or url, a.get("size"), sha)
    raise InstallError(f"the Python release {PY_RELEASE} has no {name}")


def unpack_python(archive: Path, target: Path) -> Path:
    """Unpack a standalone Python build into ``target``; returns its python program."""
    root = target.resolve()
    try:
        with tarfile.open(archive, "r:gz") as tf:
            members = tf.getmembers()
            for m in members:
                dest = (root / m.name).resolve()
                if dest != root and root not in dest.parents:
                    raise InstallError(f"{archive.name} holds an unsafe path: {m.name}")
                if m.issym() or m.islnk():
                    link = (dest.parent / m.linkname).resolve() if m.issym() else (root / m.linkname).resolve()
                    if root not in link.parents:
                        raise InstallError(f"{archive.name} holds a link out of its folder: {m.name}")
            if hasattr(tarfile, "data_filter"):
                tf.extractall(target, filter="data")
            else:  # pragma: no cover - Python without the tarfile filters
                tf.extractall(target)
    except tarfile.TarError as exc:
        raise InstallError(f"{archive.name} is not a valid archive") from exc
    py = python_in(target)
    if py is None:
        raise InstallError(f"{archive.name} holds no python program")
    if sys.platform != "win32":
        py.chmod(0o755)
    return py


_PROGRESS = re.compile(r"^Progress (\d+) of (\d+)")
_DOWNLOADING = re.compile(r"Downloading\s+(\S+?)(?:\s+\(([\d.]+\s*[kMG]B)\))?\s*$")


def _pip_args(python: Path, raw_progress: bool) -> list[str]:
    return [str(python), "-I", "-m", "pip", "install", "--no-input", "--disable-pip-version-check",
            "--no-cache-dir", "--no-warn-script-location", "--progress-bar", "raw" if raw_progress else "off",
            "--index-url", TORCH_INDEX, "--extra-index-url", GSPLAT_INDEX, "--extra-index-url", PYPI,
            *PACKAGES]


def _pip_version(python: Path, run) -> tuple[int, ...]:
    try:
        out = run([str(python), "-I", "-m", "pip", "--version"], capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.SubprocessError):
        return ()
    m = re.search(r"pip (\d+(?:\.\d+)*)", out or "")
    return _version(m.group(1)) if m else ()


def pip_install(python: Path, progress: Progress | None = None, status: Status | None = None,
                log_path: Path | None = None, popen=None, run=None) -> None:
    """Install PyTorch, gsplat and NumPy into ``python`` with its pip, reporting the downloads."""
    popen = popen or procs.popen
    run = run or procs.run
    raw = _pip_version(python, run) >= (24, 1)
    args = _pip_args(python, raw)
    tail: list[str] = []
    fh = open(log_path, "a", encoding="utf-8") if log_path else None
    try:
        if fh:
            fh.write("$ " + " ".join(args) + "\n")
        proc = popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                     errors="replace", bufsize=1)
        try:
            for line in proc.stdout:
                line = line.rstrip()
                if fh:
                    fh.write(line + "\n")
                m = _PROGRESS.match(line)
                if m:
                    if progress:
                        progress(int(m.group(1)), int(m.group(2)))
                    continue
                tail = (tail + [line])[-15:]
                m = _DOWNLOADING.search(line)
                if m and status:
                    pkg = m.group(1).rsplit("/", 1)[-1].split("-")[0]
                    status(f"downloading {pkg}" + (f" ({m.group(2)})" if m.group(2) else ""))
                elif line.startswith("Installing collected packages") and status:
                    status("installing PyTorch and gsplat")
            code = proc.wait()
        except BaseException:
            proc.kill()
            proc.wait()
            raise
    finally:
        if fh:
            fh.close()
    if code != 0:
        raise InstallError("installing PyTorch and gsplat failed:\n" + "\n".join(tail))


def check_runtime(python: Path, run=None) -> str:
    """Load PyTorch and gsplat in the splatting Python; returns their versions."""
    run = run or procs.run
    try:
        p = run([str(python), "-I", str(trainer_script()), "--check"], capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.SubprocessError) as exc:
        raise InstallError(f"the splatting Python does not start: {exc}") from exc
    out = [ln for ln in (p.stdout or "").splitlines() if ln.startswith("@ok ")]
    if p.returncode != 0 or not out:
        err = "\n".join(x for x in ((p.stdout or "").strip(), (p.stderr or "").strip()) if x)
        raise InstallError("PyTorch or gsplat does not load:\n" + (err[-1500:] or "(no output)"))
    parts = out[-1].split()  # @ok torch <v> cuda <v> gsplat <v>
    return f"PyTorch {parts[2]} (CUDA {parts[4]}), gsplat {parts[6]}"


def install_runtime(progress: Progress | None = None, status: Status | None = None, force: bool = False,
                    opener: Opener = urllib.request.urlopen, verify: bool = True, pip=None) -> dict:
    """Put the splatting Python with PyTorch and gsplat into :func:`splat_home`; returns the install record."""
    tag = platform_tag()
    if tag is None:
        raise InstallError(f"Topolux installs gsplat only on 64-bit Windows and Linux; {manual_hint()}")
    gpu = check_gpu(tag)
    home = splat_home()
    home.mkdir(parents=True, exist_ok=True)
    target = home / RUNTIME
    say = status or (lambda msg: None)
    rec = installed_record()
    if not force and rec is not None:
        return rec if up_to_date(rec) else repair_runtime(rec, progress, status, verify, pip)
    free = shutil.disk_usage(home).free / 1e9
    if free < NEEDED_GB:
        raise InstallError(f"Gaussian splatting needs about {NEEDED_GB} GB free in {home} for PyTorch and gsplat; "
                           f"{free:.1f} GB are free")
    partial = home / (RUNTIME + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir()
    try:
        asset = python_asset(tag, opener)
        say(f"downloading Python {PY_VERSION} for Gaussian splatting")
        log.info("Downloading %s", asset.url)
        fd, name = tempfile.mkstemp(suffix=".tar.gz", dir=home)
        os.close(fd)
        archive = Path(name)
        try:
            download(asset, archive, progress, opener)
            py = unpack_python(archive, partial)
        finally:
            archive.unlink(missing_ok=True)
        say(f"downloading PyTorch {TORCH} with CUDA and gsplat {GSPLAT} ({SIZE_NOTE}, first use only)")
        (pip or pip_install)(py, progress=progress, status=say, log_path=home / "install.log")
        shutil.rmtree(target, ignore_errors=True)
        os.replace(partial, target)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    py = python_in(target)
    assert py is not None
    say("checking PyTorch and gsplat")
    head = check_runtime(py) if verify else ""
    record = {"runtime": RUNTIME, "folder": str(target), "python": str(py), "python_version": PY_VERSION,
              "torch": TORCH, "cuda": CUDA, "gsplat": GSPLAT, "packages": list(PACKAGES), "gpu": gpu, "check": head,
              "installed": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (home / "installed.json").write_text(json.dumps(record, indent=2))
    for old in home.iterdir():  # earlier runtimes of older Topolux versions
        if old.is_dir() and old.name != RUNTIME and old.name.startswith("py"):
            shutil.rmtree(old, ignore_errors=True)
    log.info("Gaussian splatting is ready: %s", head or target)
    return record


def up_to_date(rec: dict) -> bool:
    """Whether an install record lists every package this Topolux puts into the splatting Python."""
    return rec.get("packages") == list(PACKAGES)


def repair_runtime(rec: dict, progress: Progress | None = None, status: Status | None = None, verify: bool = True,
                   pip=None) -> dict:
    """Add what an earlier Topolux left out to an installed splatting Python (a small download)."""
    py = python_in(Path(rec["folder"]))
    assert py is not None
    say = status or (lambda msg: None)
    say("adding missing packages to the splatting Python")
    (pip or pip_install)(py, progress=progress, status=say, log_path=splat_home() / "install.log")
    say("checking PyTorch and gsplat")
    rec = {**rec, "packages": list(PACKAGES), "check": check_runtime(py) if verify else rec.get("check", "")}
    (splat_home() / "installed.json").write_text(json.dumps(rec, indent=2))
    log.info("Gaussian splatting is ready: %s", rec["check"] or rec["folder"])
    return rec


def should_download() -> bool:
    return os.environ.get("TOPOLUX_NO_DOWNLOAD", "").strip() in ("", "0")


def ensure_runtime(progress: Progress | None = None, status: Status | None = None) -> Runtime:
    """:func:`find_runtime`, installing it first when it is missing and downloads are allowed."""
    rt = find_runtime()
    if rt is not None and up_to_date(rt.record):
        return rt
    if not should_download():
        raise InstallError("PyTorch and gsplat are not installed, and TOPOLUX_NO_DOWNLOAD stops their download; "
                           "run: topolux setup splat")
    install_runtime(progress=progress, status=status)
    rt = find_runtime()
    if rt is None:  # pragma: no cover - install_runtime raises on failure
        raise InstallError("the splatting Python was installed but cannot be found")
    return rt


def remove_runtime() -> bool:
    home = splat_home()
    if not home.exists():
        return False
    shutil.rmtree(home)
    return True

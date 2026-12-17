"""Gaussian splatting trainers (``topolux.splat`` registry).

A trainer turns the training views and the initial Gaussians into trained
Gaussians in the same frame. The built-in ``gsplat`` trainer uses the gsplat
library (Apache-2.0) and needs PyTorch with a CUDA GPU. Topolux installs
both on first use into a Python of its own (:mod:`topolux.splat.install`);
``pip install topolux[splat]`` puts them into the Python that runs Topolux
instead.
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
import threading
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from topolux.core import proc as procs
from topolux.core.registry import SPLAT_BACKENDS
from topolux.splat.gaussians import Gaussians
from topolux.splat.views import View

log = logging.getLogger(__name__)


class SplatError(RuntimeError):
    pass


@dataclass
class TrainOptions:
    iterations: int = 7000
    sh_degree: int = 3
    sh_degree_interval: int = 1000  # one more SH degree every so many steps
    ssim_weight: float = 0.2
    densify: bool = True
    device: str = "cuda"
    seed: int = 0
    scene_scale: float = 1.0
    max_gaussians: int = 0  # densification stops here; 0 = from the free GPU memory


@runtime_checkable
class SplatBackend(Protocol):
    name: str

    def train(self, views: Iterable[View], init: Gaussians, opt: TrainOptions,
              progress: Callable[[float, str], None] | None = None) -> Gaussians: ...


def in_process() -> bool:
    """True when PyTorch and gsplat are installed in the Python that runs Topolux."""
    import importlib.util

    try:
        return importlib.util.find_spec("torch") is not None and importlib.util.find_spec("gsplat") is not None
    except (ImportError, ValueError):
        return False


def _gauss(init: Gaussians) -> dict:
    return {"means": init.means, "scales": init.scales, "quats": init.quats, "opacities": init.opacities,
            "sh0": init.sh0, "shN": init.shN}


def _arrays(views, init: Gaussians):
    """Images, masks, intrinsics and poses of ``views`` (read once: views may be decoded lazily)."""
    images, masks, Ks, vms = [], [], [], []
    for v in views:
        images.append(v.image)
        masks.append(v.mask)
        Ks.append(v.K)
        vms.append(v.viewmat)
    return images, masks, Ks, vms, _gauss(init)


def _gaussians(out: dict) -> Gaussians:
    return Gaussians(out["means"], out["scales"], out["quats"], out["opacities"], out["sh0"], out["shN"])


@SPLAT_BACKENDS.register("gsplat")
class GsplatTrainer:
    """3D Gaussian Splatting with the gsplat CUDA rasterizer and its default densification.

    Runs in this Python when PyTorch and gsplat are installed here
    (``pip install topolux[splat]``); otherwise in the Python that Topolux
    installs for splatting on first use (:mod:`topolux.splat.install`).
    """

    name = "gsplat"

    def train(self, views, init, opt, progress=None):
        if not views:
            raise SplatError("no training views")
        if in_process():
            return self._train_here(views, init, opt, progress)  # pragma: no cover - needs a CUDA GPU
        return self._train_in_runtime(views, init, opt, progress)

    def _train_here(self, views, init, opt, progress):  # pragma: no cover - needs a CUDA GPU
        from topolux.splat import gsplat_train

        images, masks, Ks, vms, g = _arrays(views, init)
        try:
            out = gsplat_train.train(images, masks, Ks, vms, g, asdict(opt), progress)
        except gsplat_train.TrainError as exc:
            raise SplatError(str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            msg = gsplat_train.explain(exc)
            if msg is None:
                raise
            raise SplatError(msg) from exc
        log.info("gsplat: %d Gaussians, final loss %.4f", len(out["means"]), float(out["loss"]))
        return _gaussians(out)

    def _train_in_runtime(self, views, init, opt, progress, popen=None):
        from topolux.sfm.install import InstallError
        from topolux.splat import gsplat_train, install

        def status(msg: str) -> None:
            log.info("%s", msg)
            if progress:
                progress(0.0, msg)

        def downloaded(done: int, total: int | None) -> None:
            if progress and total:
                progress(0.0, f"downloading for Gaussian splatting: {done / 1e6:.0f} of {total / 1e6:.0f} MB")

        try:
            rt = install.ensure_runtime(progress=downloaded, status=status)
            script = install.trainer_script()
        except InstallError as exc:
            raise SplatError(str(exc)) from exc
        with tempfile.TemporaryDirectory(prefix="topolux-splat-") as tmp:
            job, result = Path(tmp) / "job.npz", Path(tmp) / "result.npz"
            # the views go to the job file one at a time: only the trainer holds them all
            gsplat_train.write_job(job, views, _gauss(init), asdict(opt))
            args = [str(rt.python), "-I", str(script), str(job), str(result)]
            log.info("training in the splatting Python: %s", rt.describe())
            code, error, tail = run_trainer(args, progress, popen)
            if code != 0 or not result.is_file():
                if error:
                    raise SplatError(error)
                raise SplatError(f"the splatting trainer stopped (exit {code}):\n" + "\n".join(tail))
            with np.load(result, allow_pickle=False) as z:
                out = {k: z[k] for k in z.files}
        log.info("gsplat: %d Gaussians, final loss %.4f", len(out["means"]), float(out.get("loss", np.nan)))
        return _gaussians(out)


def run_trainer(args: list[str], progress=None, popen=None) -> tuple[int, str, list[str]]:
    """Run the trainer script; passes its ``@progress`` lines on. Returns (exit code, error message, last lines)."""
    popen = popen or procs.popen
    proc = popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                 errors="replace", bufsize=1)
    state = {"frac": 0.0, "msg": "starting PyTorch", "error": "", "tail": []}
    lock = threading.Lock()

    def read():
        for line in proc.stdout:
            line = line.rstrip()
            with lock:
                if line.startswith("@progress "):
                    parts = line.split(" ", 2)
                    try:
                        state["frac"] = float(parts[1])
                    except (IndexError, ValueError):
                        pass
                    state["msg"] = parts[2] if len(parts) > 2 else ""
                elif line.startswith("@error "):
                    state["error"] = line[7:]
                elif line:
                    state["tail"] = (state["tail"] + [line])[-20:]
                    log.debug("trainer: %s", line)

    reader = threading.Thread(target=read, name="splat-trainer", daemon=True)
    reader.start()
    try:
        while True:
            try:
                code = proc.wait(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                pass
            if progress:
                with lock:
                    f, msg = state["frac"], state["msg"]
                progress(f, msg)  # raises Cancelled after a cancel request
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    reader.join(5)
    return code, state["error"], state["tail"]


def available() -> tuple[bool, str]:
    """Whether the gsplat trainer can run here, and how (or why not)."""
    from topolux.sfm.install import InstallError
    from topolux.splat import install

    if in_process():
        try:
            import gsplat
            import torch
        except Exception as exc:  # noqa: BLE001
            return False, f"PyTorch or gsplat does not load: {exc}"
        if not torch.cuda.is_available():
            return False, "no CUDA GPU for the PyTorch in this Python"
        return True, f"gsplat {getattr(gsplat, '__version__', '')} on {torch.cuda.get_device_name(0)}"
    try:
        install.trainer_script()
    except InstallError as exc:
        return False, str(exc)
    rt = install.find_runtime()
    if rt is not None:
        return True, f"{rt.describe()} in {rt.record['folder']}"
    if install.platform_tag() is None:
        return False, install.manual_hint()
    try:
        gpu = install.check_gpu()
    except InstallError as exc:
        return False, str(exc)
    return False, (f"installs itself on first use for {gpu} ({install.SIZE_NOTE}); "
                   "to install it now: topolux setup splat")

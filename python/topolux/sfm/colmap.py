"""COLMAP engine wrapper (command-line interface, or pycolmap when no program is installed).

COLMAP option names changed between releases (for example
``SiftExtraction.use_gpu`` became ``FeatureExtraction.use_gpu``). The
wrapper reads ``colmap <command> -h`` once per command and uses the first
option name that the installed version knows, so one code path serves
COLMAP 3.9 to 4.x.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np

from topolux.core.config import SfmSection
from topolux.core.events import report_progress
from topolux.core.model import ImageRecord, ImageSet, Reconstruction
from topolux.core.registry import SFM_BACKENDS
from topolux.georef import crs as crsmod
from topolux.sfm.base import SfmResult
from topolux.sfm.colmap_model import read_model_txt
from topolux.sfm.pairs import exhaustive_pairs, sequential_pairs, spatial_pairs

log = logging.getLogger(__name__)

_OPT = re.compile(r"--([A-Za-z_]+(?:\.[A-Za-z_]+)*)")

RunFn = Callable[[list[str], bool], str]


class ColmapError(RuntimeError):
    pass


_GPU_COUNT: int | None = None


def nvidia_gpu_count() -> int:
    """Number of NVIDIA GPUs that ``nvidia-smi -L`` lists (0 without a driver), cached."""
    global _GPU_COUNT
    if _GPU_COUNT is None:
        exe = shutil.which("nvidia-smi")
        n = 0
        if exe:
            try:
                out = subprocess.run([exe, "-L"], capture_output=True, text=True, timeout=10).stdout
                n = sum(1 for line in out.splitlines() if line.startswith("GPU"))
            except (OSError, subprocess.SubprocessError):
                n = 0
        _GPU_COUNT = n
    return _GPU_COUNT


class ColmapRunner:
    def __init__(self, exe: str = "colmap", log_path: Path | None = None, run: RunFn | None = None,
                 gpus: Callable[[], int] | None = None):
        self.exe = exe
        self.log_path = Path(log_path) if log_path else None
        self._run = run or self._subprocess
        self._gpus = gpus or nvidia_gpu_count
        self._help: dict[str, str] = {}

    def _subprocess(self, args: list[str], capture: bool) -> str:
        if shutil.which(args[0]) is None and not Path(args[0]).exists():
            raise ColmapError(f"COLMAP executable {args[0]!r} not found; install COLMAP or set sfm.colmap")
        if capture:
            p = subprocess.run(args, capture_output=True, text=True)
            return (p.stdout or "") + (p.stderr or "")
        log_fh = open(self.log_path, "a") if self.log_path else subprocess.DEVNULL
        try:
            if self.log_path:
                log_fh.write("\n$ " + " ".join(args) + "\n")
                log_fh.flush()
            proc = subprocess.Popen(args, stdout=log_fh, stderr=subprocess.STDOUT)
            try:
                while True:
                    try:
                        code = proc.wait(timeout=0.5)
                        break
                    except subprocess.TimeoutExpired:
                        report_progress(None)  # raises Cancelled after a cancel request
            except BaseException:
                proc.kill()
                proc.wait()
                raise
        finally:
            if self.log_path:
                log_fh.close()
        if code != 0:
            raise ColmapError(f"colmap {args[1]} failed (exit {code}); see {self.log_path}")
        return ""

    def help(self, cmd: str = "") -> str:
        if cmd not in self._help:
            args = [self.exe, cmd, "-h"] if cmd else [self.exe, "-h"]
            self._help[cmd] = self._run(args, True)
        return self._help[cmd]

    def options(self, cmd: str) -> set[str]:
        return set(_OPT.findall(self.help(cmd)))

    def has_command(self, cmd: str) -> bool:
        text = self.help(cmd)
        return bool(text) and "Unknown command" not in text and "not a valid command" not in text.lower() and \
            bool(self.options(cmd))

    def pick(self, cmd: str, *names: str) -> str | None:
        opts = self.options(cmd)
        for n in names:
            if n in opts:
                return n
        return None

    def has_cuda(self) -> bool:
        head = self.help("")
        return "with CUDA" in head and "without CUDA" not in head

    def gpu_usable(self) -> bool:
        """A CUDA build of COLMAP and at least one NVIDIA GPU on this machine."""
        return self.has_cuda() and self._gpus() > 0

    def __call__(self, cmd: str, required: dict[str, object], optional: dict[tuple[str, ...], object] | None = None,
                 extra: dict[str, object] | None = None) -> None:
        args = [self.exe, cmd]
        for k, v in required.items():
            args += [f"--{k}", _fmt(v)]
        for names, v in (optional or {}).items():
            if v is None:
                continue
            name = self.pick(cmd, *names)
            if name is None:
                log.debug("colmap %s: none of %s supported, skipped", cmd, names)
                continue
            args += [f"--{name}", _fmt(v)]
        for k, v in (extra or {}).items():
            args += [f"--{k}", _fmt(v)]
        log.info("colmap %s", cmd)
        report_progress(None, f"COLMAP {cmd}")
        self._run(args, False)


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "1" if v else "0"
    return str(v)


def _gpu(runner: ColmapRunner, setting: str) -> bool:
    if setting == "yes":
        return True
    if setting == "no":
        return False
    return runner.gpu_usable()


def _prior_enu(images: list[ImageRecord]) -> np.ndarray | None:
    pri = [im.prior for im in images]
    if any(p is None for p in pri):
        return None
    llh = np.array([(p.lat, p.lon, p.h) for p in pri])
    lat0, lon0, h0 = llh.mean(axis=0)
    return crsmod.transform(llh, "EPSG:4979", crsmod.local_enu_crs(lat0, lon0, h0))


def remap_to_imageset(model: Reconstruction, names: dict[int, str], images: ImageSet) -> Reconstruction:
    """Re-key a COLMAP model by the image ids of ``images``."""
    by_name = images.by_name()
    out = Reconstruction(cameras=dict(model.cameras), point_ids=model.point_ids, points=model.points,
                         colors=model.colors, errors=model.errors, frame=model.frame)
    for cid, name in names.items():
        rec = by_name.get(name)
        if rec is None:
            log.warning("COLMAP image %s is not in the image set", name)
            continue
        cam = model.cameras[model.images[cid].camera_id]
        new = ImageRecord.from_dict(rec.to_dict())
        new.camera_id = cam.id
        out.images[rec.id] = new
        out.poses[rec.id] = model.poses[cid]
        out.observations[rec.id] = model.observations[cid]
    for rec in images.images.values():  # keep unregistered images for statistics
        out.images.setdefault(rec.id, rec)
    return out


@SFM_BACKENDS.register("colmap")
class ColmapBackend:
    name = "colmap"

    def __init__(self, runner: ColmapRunner | None = None):
        self.runner = runner

    def run(self, images: ImageSet, image_dir: Path, workdir: Path, cfg: SfmSection, threads: int) -> SfmResult:
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        r = self.runner or colmap_runner(cfg.colmap, workdir / "colmap.log", auto_download=cfg.auto_download)
        db = workdir / "database.db"
        for p in (db, workdir / "database.db-wal", workdir / "database.db-shm"):
            p.unlink(missing_ok=True)
        use_gpu = _gpu(r, cfg.use_gpu)
        x = cfg.extra_args

        # 1. features, one extractor run per camera group so each group gets one camera
        groups: dict[int, list[ImageRecord]] = {}
        for im in sorted(images.images.values(), key=lambda i: i.name):
            groups.setdefault(0 if cfg.single_camera else im.camera_id, []).append(im)
        for gid, ims in groups.items():
            lst = workdir / f"images_group{gid}.txt"
            lst.write_text("\n".join(i.name for i in ims) + "\n")
            cam = images.cameras.get(ims[0].camera_id)
            params = None
            if cam is not None and cfg.camera_model in ("OPENCV", "PINHOLE", "SIMPLE_RADIAL", "RADIAL",
                                                       "SIMPLE_PINHOLE", "FULL_OPENCV"):
                from topolux.core.camera import from_brown

                params = ",".join(f"{v:.6f}" for v in from_brown(cfg.camera_model, cam.brown))
            r("feature_extractor",
              {"database_path": db, "image_path": image_dir, "image_list_path": lst},
              {("ImageReader.camera_model",): cfg.camera_model,
               ("ImageReader.single_camera",): True,
               ("ImageReader.camera_params",): params,
               ("FeatureExtraction.max_image_size", "SiftExtraction.max_image_size"): cfg.max_image_size,
               ("SiftExtraction.max_num_features",): cfg.max_num_features,
               ("FeatureExtraction.use_gpu", "SiftExtraction.use_gpu"): use_gpu,
               ("FeatureExtraction.num_threads", "SiftExtraction.num_threads"): threads},
              x.get("feature_extractor"))

        # 2. matching
        ordered = sorted(images.images.values(), key=lambda i: i.name)
        match_gpu = {("FeatureMatching.use_gpu", "SiftMatching.use_gpu"): use_gpu,
                     ("FeatureMatching.num_threads", "SiftMatching.num_threads"): threads}
        pairing = cfg.pairing
        enu = _prior_enu(ordered) if pairing == "spatial" else None
        if pairing == "spatial" and enu is None:
            pairing = "exhaustive" if len(ordered) <= 300 else "sequential"
            log.warning("no position priors for spatial pairing; using %s matching", pairing)
        if pairing == "spatial":
            pairs = spatial_pairs(enu, cfg.neighbors, cfg.max_pair_distance_m)
        elif pairing == "sequential":
            pairs = sequential_pairs(len(ordered), cfg.sequential_overlap)
        else:
            pairs = exhaustive_pairs(len(ordered))
        pl = workdir / "match_pairs.txt"
        pl.write_text("".join(f"{ordered[i].name} {ordered[j].name}\n" for i, j in pairs))
        r("matches_importer", {"database_path": db, "match_list_path": pl, "match_type": "pairs"}, match_gpu,
          x.get("matches_importer"))

        # 3. mapping
        sparse = workdir / "sparse"
        if sparse.exists():
            shutil.rmtree(sparse)
        sparse.mkdir()
        mapper = "global_mapper" if cfg.mapper == "global" else "mapper"
        if mapper == "global_mapper" and not r.has_command("global_mapper"):
            log.warning("this COLMAP has no global_mapper; using the incremental mapper")
            mapper = "mapper"
        r(mapper, {"database_path": db, "image_path": image_dir, "output_path": sparse},
          {("Mapper.num_threads", "GlobalMapper.num_threads"): threads}, x.get(mapper))

        model_dir = _largest_model(sparse)
        txt = workdir / "sparse_txt"
        txt.mkdir(exist_ok=True)
        r("model_converter", {"input_path": model_dir, "output_path": txt, "output_type": "TXT"})
        model, names = read_model_txt(txt)
        recon = remap_to_imageset(model, names, images)
        return SfmResult(recon, {"colmap_model": model_dir, "pairs": int(len(pairs)), "pairing": pairing,
                                 "mapper": mapper, "gpu": use_gpu, "colmap": str(r.exe)})


def _largest_model(sparse: Path) -> Path:
    cands = [d for d in sparse.iterdir() if d.is_dir() and any((d / f).exists() for f in ("images.bin", "images.txt"))]
    if not cands and any((sparse / f).exists() for f in ("images.bin", "images.txt")):
        return sparse
    if not cands:
        raise ColmapError("COLMAP produced no model; check image overlap and the log")

    def size(d: Path) -> int:
        f = d / "images.bin" if (d / "images.bin").exists() else d / "images.txt"
        return f.stat().st_size

    return max(cands, key=size)


def colmap_runner(configured: str = "colmap", log_path: Path | None = None, *, auto_download: bool = True,
                  progress: Callable[[int, int | None], None] | None = None):
    """The runner for COLMAP steps on this computer.

    Uses the COLMAP program when one is found (see :mod:`topolux.sfm.locate`).
    On 64-bit Windows with an NVIDIA GPU and no COLMAP yet, it first
    downloads the official CUDA build once (``auto_download``), because
    the GPU makes matching much faster and enables dense matching.
    Otherwise it falls back to pycolmap, which installs with Topolux.
    """
    from topolux.sfm import install, locate, pycolmap_runner

    loc = locate.find_colmap(configured)
    if loc is None and auto_download and _should_download():
        try:
            install.install_colmap(progress=progress or _report_download)
        except install.InstallError as exc:
            log.warning("COLMAP download failed (%s); %s", exc,
                        "using pycolmap" if pycolmap_runner.available() else "no COLMAP to use")
        loc = locate.find_colmap(configured)
    if loc is not None:
        return ColmapRunner(loc.path, log_path)
    if pycolmap_runner.available():
        log.info("No COLMAP program found; running COLMAP through pycolmap")
        return pycolmap_runner.PycolmapRunner(log_path)
    raise ColmapError(f"COLMAP was not found and pycolmap is not installed; {install.manual_hint()}")


def _should_download() -> bool:
    import os

    from topolux.sfm import install, pycolmap_runner

    if os.environ.get("TOPOLUX_NO_DOWNLOAD", "").strip() not in ("", "0"):
        return False
    if not install.can_download():
        return False
    return nvidia_gpu_count() > 0 or not pycolmap_runner.available()


def _report_download(done: int, total: int | None) -> None:
    mb = done / 1e6
    if total:
        report_progress(done / total, f"Downloading COLMAP: {mb:.0f} of {total / 1e6:.0f} MB")
    else:
        report_progress(None, f"Downloading COLMAP: {mb:.0f} MB")

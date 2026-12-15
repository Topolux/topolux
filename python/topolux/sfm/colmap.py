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
import sqlite3
import subprocess
import threading
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import numpy as np

from topolux.core import proc as procs
from topolux.core.config import SfmSection
from topolux.core.events import report_progress
from topolux.core.model import ImageRecord, ImageSet, Reconstruction
from topolux.core.registry import SFM_BACKENDS
from topolux.georef import crs as crsmod
from topolux.sfm.base import SfmResult
from topolux.sfm.colmap_model import read_model_txt
from topolux.sfm.pairs import (
    descriptors,
    exhaustive_pairs,
    group_sequential_pairs,
    merge_pairs,
    retrieval_pairs,
    sequential_pairs,
    spatial_pairs,
)

log = logging.getLogger(__name__)

_OPT = re.compile(r"--([A-Za-z_]+(?:\.[A-Za-z_]+)*)")

RunFn = Callable[[list[str], bool], str]


class ColmapError(RuntimeError):
    pass


class StepProgress:
    """Reads COLMAP's log lines and keeps how far the running step is.

    COLMAP prints a line per image for the long steps, for example
    ``Processing view 12 / 86 for DJI_0012.JPG`` (PatchMatch stereo, once per
    pass) or ``Fusing image [40/86]``. :meth:`feed` runs in the thread that
    reads the output; the caller's thread reads :attr:`fraction` and
    :attr:`message` and reports them.
    """

    PATTERNS = (
        (re.compile(r"Processing view (\d+) / (\d+)"), "depth map"),
        (re.compile(r"Fusing image \[(\d+)/(\d+)\]"), "fusing image"),
        (re.compile(r"Undistorting image \[(\d+)/(\d+)\]"), "undistorting image"),
        (re.compile(r"Processed file \[(\d+)/(\d+)\]"), "features of image"),
        (re.compile(r"Processing block \[(\d+)/(\d+)"), "matching block"),
    )

    def __init__(self, passes: int = 1):
        self.passes = max(1, passes)
        self.views = 0
        self.fraction: float | None = None
        self.message = ""

    def feed(self, line: str) -> bool:
        """Take one output line; True when it moved the progress."""
        for pat, label in self.PATTERNS:
            m = pat.search(line)
            if not m:
                continue
            k, n = int(m.group(1)), max(1, int(m.group(2)))
            if label == "depth map":
                # one line per view and pass; views whose maps exist are skipped silently
                # with several GPU jobs the views start out of order, so count them
                self.views += 1
                total = n * self.passes
                self.fraction = min(1.0, (self.views - 1) / total)
                done = (self.views - 1) % n + 1 if self.views <= total else n
                which = "" if self.passes == 1 else (" (photometric)" if self.views <= n else " (geometric)")
                self.message = f"depth map {done} of {n}{which}"
            else:
                self.fraction = min(1.0, (k - 1) / n)
                self.message = f"{label} {k} of {n}"
            return True
        return False


_GPU_COUNT: int | None = None


def nvidia_gpu_count() -> int:
    """Number of NVIDIA GPUs that ``nvidia-smi -L`` lists (0 without a driver), cached."""
    global _GPU_COUNT
    if _GPU_COUNT is None:
        exe = shutil.which("nvidia-smi")
        n = 0
        if exe:
            try:
                out = procs.run([exe, "-L"], capture_output=True, text=True, timeout=10).stdout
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
        self._span = (0.0, 1.0)
        self._cmd = ""
        self._tracker = StepProgress()

    def _subprocess(self, args: list[str], capture: bool) -> str:
        if shutil.which(args[0]) is None and not Path(args[0]).exists():
            raise ColmapError(f"COLMAP executable {args[0]!r} not found; install COLMAP or set sfm.colmap")
        if capture:
            p = procs.run(args, capture_output=True, text=True)
            return (p.stdout or "") + (p.stderr or "")
        log_fh = open(self.log_path, "a", encoding="utf-8") if self.log_path else None
        tracker = self._tracker
        lo, hi = self._span
        lock = threading.Lock()
        try:
            if log_fh:
                log_fh.write("\n$ " + " ".join(args) + "\n")
                log_fh.flush()
            proc = procs.popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    encoding="utf-8", errors="replace", bufsize=1)

            def read():
                for line in proc.stdout:
                    with lock:
                        if log_fh and not log_fh.closed:
                            log_fh.write(line)
                    tracker.feed(line)
                with lock:
                    if log_fh and not log_fh.closed:
                        log_fh.flush()

            reader = threading.Thread(target=read, name="colmap-output", daemon=True)
            reader.start()
            started = last_log = time.monotonic()
            last_msg = ""
            try:
                while True:
                    try:
                        code = proc.wait(timeout=0.5)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    frac, msg = tracker.fraction, tracker.message
                    text = f"COLMAP {self._cmd}: {msg}" if msg else f"COLMAP {self._cmd}"
                    # raises Cancelled after a cancel request
                    report_progress(None if frac is None else lo + (hi - lo) * frac, text)
                    now = time.monotonic()
                    if (msg != last_msg and now - last_log >= 15) or now - last_log >= 60:
                        log.info("COLMAP %s: %s (%s)", self._cmd, msg or "running", _clock(now - started))
                        last_log, last_msg = now, msg
            except BaseException:
                proc.kill()
                proc.wait()
                raise
            reader.join(5)
        finally:
            if log_fh:
                # the reader may still run after a cancel; it stops writing once the file is closed
                with lock:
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
                 extra: dict[str, object] | None = None, span: tuple[float, float] = (0.0, 1.0),
                 passes: int | None = None) -> None:
        """Run one COLMAP step; ``span`` is the part of the stage's progress bar that it fills.

        ``passes``: how often COLMAP prints the per-image lines (two for PatchMatch with the
        geometric pass, unless the photometric maps already exist)."""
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
        log.info("COLMAP %s: %s", cmd, " ".join(args[2:]))
        report_progress(span[0], f"COLMAP {cmd}")
        geom = any(names[0].endswith("geom_consistency") and v for names, v in (optional or {}).items())
        self._cmd, self._span = cmd, span
        if passes is None:
            passes = 2 if cmd == "patch_match_stereo" and geom else 1
        self._tracker = StepProgress(passes=passes)
        started = time.monotonic()
        self._run(args, False)
        report_progress(span[1], f"COLMAP {cmd} done")
        log.info("COLMAP %s done in %s", cmd, _clock(time.monotonic() - started))


def _clock(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min {seconds % 60:02d} s"
    return f"{seconds // 3600} h {seconds % 3600 // 60:02d} min"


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


EXHAUSTIVE_MAX = 300  # "auto" pairing matches every pair up to this many images


def video_labels(images: list[ImageRecord]) -> list[str]:
    """Folder of each image when it holds video key frames (``video_*``), else ""."""
    out = []
    for im in images:
        parts = im.name.replace("\\", "/").split("/")
        out.append(parts[-2] if len(parts) > 1 and parts[-2].startswith("video_") else "")
    return out


def oblique_inputs(images: list[ImageRecord]):
    """View direction (east, north, up; NaN when unknown), height above the take-off point and rig frame
    of each photo, and whether the block holds oblique photos or a rig."""
    from topolux.check.footprint import camera_axes
    from topolux.sfm.pairs import OBLIQUE_DEG

    n = len(images)
    view = np.full((n, 3), np.nan)
    height = np.full(n, np.nan)
    frame = np.full(n, -1)
    for k, im in enumerate(images):
        if im.gimbal is not None and all(v is not None for v in im.gimbal[:2]):
            yaw, pitch, roll = im.gimbal
            view[k] = camera_axes(yaw, pitch, roll or 0.0)[:, 2]
        h = im.meta.get("relative_alt")
        if h is not None:
            height[k] = float(h)
        if im.meta.get("rig_frame") is not None:
            frame[k] = int(im.meta["rig_frame"])
    if np.isfinite(height).any():
        height[~np.isfinite(height)] = np.nanmedian(height)
    tilt = np.degrees(np.arccos(np.clip(-view[:, 2], -1.0, 1.0)))
    oblique = bool(np.any(np.nan_to_num(tilt) > OBLIQUE_DEG) or np.any(frame >= 0))
    return view, height, frame, oblique


def _spatial(ordered: list[ImageRecord], enu: np.ndarray, cfg: SfmSection, sel: np.ndarray | None = None):
    """Spatial pairs, by the ground each photo sees when the block holds oblique photos or a rig."""
    from topolux.sfm.pairs import oblique_pairs

    imgs = ordered if sel is None else [ordered[k] for k in sel]
    view, height, frame, oblique = oblique_inputs(imgs)
    if not oblique:
        return spatial_pairs(enu, cfg.neighbors, cfg.max_pair_distance_m), False
    return oblique_pairs(enu, view, height, cfg.neighbors, frame if (frame >= 0).any() else None), True


def choose_pairs(ordered: list[ImageRecord], image_dir: Path, cfg: SfmSection, threads: int = 1):
    """Image pairs to match and the pairing actually used."""
    n = len(ordered)
    pairing = cfg.pairing
    labels = video_labels(ordered)

    def retrieval(k):
        desc = descriptors([Path(image_dir) / im.name for im in ordered], threads)
        return retrieval_pairs(desc, k, np.array(labels))

    if pairing == "spatial":
        enu = _prior_enu(ordered)
        if enu is None:
            pairing = "exhaustive" if n <= EXHAUSTIVE_MAX else "auto"
            log.warning("not every image has a position for spatial pairing; using %s matching", pairing)
        else:
            pairs, obl = _spatial(ordered, enu, cfg)
            return pairs, "spatial-oblique" if obl else "spatial"
    if pairing == "exhaustive":
        return exhaustive_pairs(n), "exhaustive"
    if pairing == "sequential":
        seq = sequential_pairs(n, cfg.sequential_overlap)
        if cfg.loop_closure and n > cfg.sequential_overlap + 2:
            return merge_pairs(seq, retrieval(max(3, cfg.retrieval_neighbors // 4))), "sequential+loops"
        return seq, "sequential"
    if pairing == "retrieval":
        return merge_pairs(retrieval(cfg.retrieval_neighbors), group_sequential_pairs(labels, 3)), "retrieval"
    # auto
    if n <= EXHAUSTIVE_MAX:
        return exhaustive_pairs(n), "exhaustive"
    parts = [retrieval(cfg.retrieval_neighbors), group_sequential_pairs(labels, cfg.sequential_overlap)]
    with_prior = [k for k, im in enumerate(ordered) if im.prior is not None and max(im.prior.sigma[:2]) <= 1.0]
    if len(with_prior) > 2:
        enu = _prior_enu([ordered[k] for k in with_prior])
        sp, _ = _spatial(ordered, enu, cfg, np.asarray(with_prior))
        parts.append(np.asarray(with_prior)[sp])
    return merge_pairs(*parts), "auto"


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

    def run(self, images: ImageSet, image_dir: Path, workdir: Path, cfg: SfmSection, threads: int,
            masks: Path | None = None) -> SfmResult:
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
        n_done, n_all = 0, max(1, len(images.images))
        for gid, ims in groups.items():
            span = (0.3 * n_done / n_all, 0.3 * (n_done + len(ims)) / n_all)
            n_done += len(ims)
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
               ("ImageReader.mask_path",): masks,
               ("ImageReader.single_camera",): True,
               ("ImageReader.camera_params",): params,
               ("FeatureExtraction.max_image_size", "SiftExtraction.max_image_size"): cfg.max_image_size,
               ("SiftExtraction.max_num_features",): cfg.max_num_features,
               ("FeatureExtraction.use_gpu", "SiftExtraction.use_gpu"): use_gpu,
               ("FeatureExtraction.num_threads", "SiftExtraction.num_threads"): threads},
              x.get("feature_extractor"), span=span)

        # 2. matching
        ordered = sorted(images.images.values(), key=lambda i: i.name)
        match_gpu = {("FeatureMatching.use_gpu", "SiftMatching.use_gpu"): use_gpu,
                     ("FeatureMatching.num_threads", "SiftMatching.num_threads"): threads}
        pairs, pairing = choose_pairs(ordered, image_dir, cfg, threads)
        pl = workdir / "match_pairs.txt"
        # the pair list separates names by spaces, so names with spaces get a stand-in while matching
        alias = alias_spaced_names(db)
        nm = [alias.get(im.name, im.name) for im in ordered]
        pl.write_text("".join(f"{nm[i]} {nm[j]}\n" for i, j in pairs))
        try:
            r("matches_importer", {"database_path": db, "match_list_path": pl, "match_type": "pairs"}, match_gpu,
              x.get("matches_importer"), span=(0.3, 0.6))
        finally:
            restore_names(db, alias)
        check_matches(db, len(ordered))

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
          {("Mapper.num_threads", "GlobalMapper.num_threads"): threads}, x.get(mapper), span=(0.6, 0.97))

        model_dir = _largest_model(sparse)
        txt = workdir / "sparse_txt"
        txt.mkdir(exist_ok=True)
        r("model_converter", {"input_path": model_dir, "output_path": txt, "output_type": "TXT"}, span=(0.97, 1.0))
        model, names = read_model_txt(txt)
        recon = remap_to_imageset(model, names, images)
        return SfmResult(recon, {"colmap_model": model_dir, "pairs": int(len(pairs)), "pairing": pairing,
                                 "mapper": mapper, "gpu": use_gpu, "colmap": str(r.exe)})


def alias_spaced_names(db: Path) -> dict[str, str]:
    """Rename images whose name holds white space in the COLMAP database; returns {real name: stand-in}.

    COLMAP reads the image pairs of ``matches_importer`` as space separated
    names, so ``IMG 1.jpg`` would be read as ``IMG``. The stand-ins hold no
    space and stay in the database only while matching (:func:`restore_names`).
    """
    if not Path(db).is_file():
        return {}
    with closing(sqlite3.connect(db)) as con:
        try:
            rows = con.execute("SELECT image_id, name FROM images").fetchall()
        except sqlite3.Error:
            return {}
        taken = {n for _, n in rows}
        alias: dict[str, str] = {}
        for iid, name in rows:
            if not re.search(r"\s", name):
                continue
            stand_in = f"topolux_image_{iid}{Path(name).suffix.replace(' ', '')}"
            while stand_in in taken:
                stand_in = "_" + stand_in
            taken.add(stand_in)
            alias[name] = stand_in
        with con:
            con.executemany("UPDATE images SET name = ? WHERE name = ?", [(a, n) for n, a in alias.items()])
    return alias


def restore_names(db: Path, alias: dict[str, str]) -> None:
    """Undo :func:`alias_spaced_names`."""
    if not alias:
        return
    with closing(sqlite3.connect(db)) as con, con:
        con.executemany("UPDATE images SET name = ? WHERE name = ?", list(alias.items()))


def check_matches(db: Path, n_images: int) -> None:
    """Stop with a clear message when no image pair has verified matches."""
    if not Path(db).is_file() or n_images < 2:
        return
    with closing(sqlite3.connect(db)) as con:
        try:
            (n,) = con.execute("SELECT COUNT(*) FROM two_view_geometries WHERE rows > 0").fetchone()
        except sqlite3.Error:
            return
    if n == 0:
        raise ColmapError(f"no two of the {n_images} images could be matched; the images need to overlap "
                          "(about two thirds), be sharp and show texture. The COLMAP log has the details.")
    log.info("%d image pairs have verified matches", n)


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

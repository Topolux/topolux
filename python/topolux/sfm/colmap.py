"""COLMAP engine wrapper (command-line interface, or pycolmap when no program is installed).

COLMAP option names changed between releases (for example
``SiftExtraction.use_gpu`` became ``FeatureExtraction.use_gpu``). The
wrapper reads ``colmap <command> -h`` once per command and uses the first
option name that the installed version knows, so one code path serves
COLMAP 3.9 to 4.x.
"""

from __future__ import annotations

import collections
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
    """A COLMAP step that failed. ``command`` and ``code`` are set when the program stopped with an
    exit code; ``messages`` holds its last error lines."""

    def __init__(self, message: str, command: str | None = None, code: int | None = None,
                 messages: tuple[str, ...] = ()):
        super().__init__(message)
        self.command = command
        self.code = code
        self.messages = tuple(messages)


# exit codes of a program that stopped on its own error (Windows status codes and POSIX signals)
_EXIT_CODES = {
    0xC0000005: "memory access error inside the program",
    0xC0000409: "the program stopped itself after an internal check failed",
    0xC00000FD: "stack overflow",
    0xC0000374: "heap corruption",
    0xC0000017: "out of memory",
    0xC000009A: "out of memory",
    0xC0000135: "a library (DLL) of the program is missing",
    0xC000013A: "stopped by the user (Ctrl+C)",
    0xC0000142: "the program could not start",
    0xC000001D: "an instruction the processor does not support",
    3: "the program stopped itself (abort)",
}
_SIGNALS = {11: "memory access error inside the program", 6: "the program stopped itself (abort)",
            9: "stopped from outside, often by the system when memory runs out", 4: "illegal instruction",
            7: "bus error", 15: "stopped from outside"}


def describe_exit(code: int) -> str:
    """Plain words for the exit code of a program that failed (Windows status codes, POSIX signals)."""
    if code < 0:
        sig = -code
        return f"{_SIGNALS.get(sig, 'stopped by a signal')} (signal {sig})"
    u = code & 0xFFFFFFFF
    text = _EXIT_CODES.get(u)
    if u >= 0x80000000:
        return f"{text or 'the program stopped on an error'} (0x{u:08X})"
    if code >= 128 and code - 128 in _SIGNALS:  # shells report a signal as 128 + its number
        return f"{_SIGNALS[code - 128]} (signal {code - 128})"
    return text or f"exit code {code}"


_ERROR_LINE = re.compile(r"^(?:[EF]\d{4,8}\s|ERROR|Error|error:|Check failed|terminate called|"
                         r"std::|CUDA error|.*\bout of memory\b|.*\bexception\b)")


def error_lines(lines, keep: int = 5) -> tuple[str, ...]:
    """The last error lines of a COLMAP log (glog E and F lines, failed checks, exceptions)."""
    found = [ln.strip() for ln in lines if _ERROR_LINE.match(ln.strip())]
    return tuple(found[-keep:])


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

    # the steps of the mappers, which print no count of their own: each start, each round and each
    # finished step is noted at once, so a long step reads as working, not as stopped
    STEPS = (
        (re.compile(r"=== Reconstructing component (\d+) / (\d+) with (\d+) images"), "component"),
        (re.compile(r"=== Running (.+?) ==="), "step"),
        (re.compile(r"Global bundle adjustment iteration (\d+)"), "round"),
        (re.compile(r"\] ([A-Z][A-Za-z ]+?) done in ([\d.]+) seconds"), "done"),
        (re.compile(r"Decomposing relative poses"), "relative poses"),
        (re.compile(r"Building correspondence graph"), "reading the matches"),
        (re.compile(r"Registering image #\d+ \((\d+)\)"), "registered"),
        (re.compile(r"compiled without (?:support for )?CUDA"), "no gpu"),
    )

    def __init__(self, passes: int = 1):
        self.passes = max(1, passes)
        self.views = 0
        self.fraction: float | None = None
        self.message = ""
        self.notes: collections.deque[str] = collections.deque()  # lines to log now
        self._component = ""
        self._no_gpu = False

    def feed(self, line: str) -> bool:
        """Take one output line; True when it moved the progress."""
        for pat, kind in self.STEPS:
            m = pat.search(line)
            if not m:
                continue
            if kind == "component":
                k, n, photos = m.groups()
                self._component = f"model {k} of {n} ({photos} photos): " if n != "1" else ""
                if n != "1":
                    self.notes.append(f"model {k} of {n}, {photos} photos")
                return True
            if kind == "done":
                self.notes.append(f"{m.group(1).lower()} done in {_clock(float(m.group(2)))}")
                return True
            if kind == "no gpu":
                if not self._no_gpu:
                    self._no_gpu = True
                    self.notes.append("this COLMAP build has no GPU solvers, so the solving steps run on the CPU")
                return True
            if kind == "registered":
                self.message = f"{self._component}photos registered: {m.group(1)}"
                return True
            if kind == "step":
                text = m.group(1).strip().lower()
            elif kind == "round":
                text = f"bundle adjustment, round {m.group(1)}"
            else:
                text = kind
            self.message = self._component + text
            self.notes.append(self.message)
            return True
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
        tail: collections.deque[str] = collections.deque(maxlen=400)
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
                        tail.append(line)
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
                    while tracker.notes:
                        log.info("COLMAP %s: %s (%s)", self._cmd, tracker.notes.popleft(), _clock(now - started))
                        last_log, last_msg = now, msg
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
            with lock:
                msgs = error_lines(list(tail))
            last = f"; last messages: {' | '.join(msgs)}" if msgs else "; no error message before it stopped"
            raise ColmapError(f"colmap {args[1]} failed (exit {code}): {describe_exit(code)}{last}; "
                              f"see {self.log_path}", command=args[1], code=code, messages=msgs)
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


PRECISE_M = 1.0  # "auto" pairing: a photo position this good (horizontal sigma) also gives spatial pairs


def positioned(ordered: list[ImageRecord], sigma: float = np.inf) -> np.ndarray:
    """Indices of the photos with a position, with a horizontal sigma up to ``sigma``."""
    ks = [k for k, im in enumerate(ordered) if im.prior is not None and max(im.prior.sigma[:2]) <= sigma]
    return np.array(ks, np.int64)


def folder_sequence_pairs(ordered: list[ImageRecord], sel, overlap: int) -> np.ndarray:
    """Each photo of ``sel`` with the next ``overlap`` photos of its folder, in shooting order
    (time taken, then name): photos taken one after the other overlap."""
    from topolux.sfm.blocks import folder_of

    groups: dict[str, list[int]] = {}
    for k in sel:
        groups.setdefault(folder_of(ordered[k].name), []).append(int(k))
    out = []
    for ks in groups.values():
        ks.sort(key=lambda k: (ordered[k].timestamp is None, ordered[k].timestamp or 0.0, ordered[k].name))
        q = sequential_pairs(len(ks), overlap)
        if len(q):
            out.append(np.sort(np.asarray(ks)[q], axis=1))
    return np.concatenate(out) if out else np.zeros((0, 2), np.int64)


def bridge_pairs(vec: np.ndarray, loose, anchored, k: int) -> np.ndarray:
    """Each photo of ``loose`` with its ``k`` most similar photos of ``anchored``: ties photos without
    a good position (taken on the ground, inside) to the positioned block."""
    loose, anchored = np.asarray(loose, np.int64), np.asarray(anchored, np.int64)
    if not len(loose) or not len(anchored):
        return np.zeros((0, 2), np.int64)
    k = min(k, len(anchored))
    sim = vec[loose] @ vec[anchored].T
    nn = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    p = np.stack([np.repeat(loose, k), anchored[nn.ravel()]], 1)
    p = np.sort(p, axis=1)
    return np.unique(p[p[:, 0] != p[:, 1]], axis=0)


def choose_pairs(ordered: list[ImageRecord], image_dir: Path, cfg: SfmSection, threads: int = 1,
                 db: Path | None = None):
    """Image pairs to match and the pairing actually used.

    ``db`` is the feature database: with it, photo similarity comes from their SIFT features
    (:mod:`topolux.sfm.words`), else from a small whole-image descriptor."""
    n = len(ordered)
    pairing = cfg.pairing
    labels = video_labels(ordered)
    cache = {}

    def similarity():
        if "v" not in cache:
            vec = None
            if db is not None and Path(db).exists():
                from topolux.sfm.words import similarity_vectors

                try:
                    vec = similarity_vectors(Path(db), [im.name for im in ordered])
                except Exception as exc:  # noqa: BLE001  (an older database layout: fall back)
                    log.warning("visual words not available (%s); using whole-image similarity", exc)
            cache["v"] = vec if vec is not None else descriptors([Path(image_dir) / im.name for im in ordered],
                                                                  threads)
        return cache["v"]

    def retrieval(k):
        return retrieval_pairs(similarity(), k, np.array(labels))

    good = positioned(ordered, np.inf if pairing == "spatial" else PRECISE_M)
    loose = np.setdiff1d(np.arange(n), good)

    def ties(parts):
        """Pairs for photos without a good position: the next photos of their folder, and their
        most similar positioned photos (when some have positions)."""
        if len(loose) and len(good):
            parts.append(folder_sequence_pairs(ordered, loose, max(2, cfg.sequential_overlap // 2)))
            parts.append(bridge_pairs(similarity(), loose, good, max(3, cfg.retrieval_neighbors // 4)))
        return parts

    if pairing == "spatial":
        if len(good) == n:
            pairs, obl = _spatial(ordered, _prior_enu(ordered), cfg)
            return pairs, "spatial-oblique" if obl else "spatial"
        if len(good) >= 3 and n > EXHAUSTIVE_MAX:
            # some photos have no good position: spatial among the others, similarity for all
            sp, obl = _spatial(ordered, _prior_enu([ordered[k] for k in good]), cfg, good)
            parts = [good[sp], retrieval(max(5, cfg.retrieval_neighbors // 2))]
            return merge_pairs(*ties(parts)), "spatial+similar"
        pairing = "exhaustive" if n <= EXHAUSTIVE_MAX else "auto"
        log.warning("not every image has a position for spatial pairing; using %s matching", pairing)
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
    frames = sum(1 for x in labels if x)
    video = frames >= 0.8 * n and n > 4 * cfg.sequential_overlap
    if n <= EXHAUSTIVE_MAX and not video:
        return exhaustive_pairs(n), "exhaustive"
    # key frames of a video: neighbours in time and frames that look alike (a place seen again) are
    # enough, matching every pair costs far more for the same model
    parts = [retrieval(cfg.retrieval_neighbors), group_sequential_pairs(labels, cfg.sequential_overlap)]
    if len(good) > 2:
        enu = _prior_enu([ordered[k] for k in good])
        sp, _ = _spatial(ordered, enu, cfg, good)
        parts.append(good[sp])
    elif len(loose):
        parts.append(folder_sequence_pairs(ordered, loose, max(2, cfg.sequential_overlap // 2)))
    return merge_pairs(*ties(parts)), "auto-video" if video else "auto"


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
        from dataclasses import replace

        from topolux.sfm import ascii as plainpaths

        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        workdir = plainpaths.short_path(workdir)
        r = self.runner or colmap_runner(cfg.colmap, workdir / "colmap.log", auto_download=cfg.auto_download)
        # names COLMAP sees: plain ASCII links where it could not open the real names
        real_names = [im.name for im in images.images.values()]
        to_colmap = {n: n for n in real_names}
        if plainpaths.needed(str(image_dir), *real_names):
            to_colmap = plainpaths.plain_names(real_names)
            image_dir = plainpaths.link_photos(image_dir, to_colmap, workdir / "photos")
            if masks is not None:
                masks = plainpaths.link_photos(masks, {f"{a}.png": f"{b}.png" for a, b in to_colmap.items()
                                                       if (Path(masks) / f"{a}.png").exists()}, workdir / "masks")
            log.info("COLMAP reads the photos through plain names in %s", image_dir)
        from_colmap = {b: a for a, b in to_colmap.items()}
        db = workdir / "database.db"
        use_gpu = _gpu(r, cfg.use_gpu)
        x = cfg.extra_args
        groups: dict[int, list[ImageRecord]] = {}
        for im in sorted(images.images.values(), key=lambda i: i.name):
            groups.setdefault(0 if cfg.single_camera else im.camera_id, []).append(im)
        # the features and matches of an earlier run that stopped later (a cancel, a failed mapper,
        # a later step) are kept when the photos and the settings they come from are the same
        state_path = workdir / "database_state.json"
        feat_key = _key("features", str(r.exe), cfg.camera_model, cfg.max_image_size, cfg.max_num_features,
                        bool(use_gpu), x.get("feature_extractor"), _masks_signature(masks),
                        [[gid, [[to_colmap[i.name], _file_sig(Path(image_dir) / to_colmap[i.name])]
                                for i in ims], _camera_params(images, ims, cfg)] for gid, ims in groups.items()])
        state = _read_state(state_path)
        reuse = db.exists() and state.get("features") == feat_key
        if not reuse:
            state = {}
            for p in (db, workdir / "database.db-wal", workdir / "database.db-shm", state_path):
                p.unlink(missing_ok=True)

        # 1. features, one extractor run per camera group so each group gets one camera
        n_done, n_all = 0, max(1, len(images.images))
        if reuse:
            log.info("the features of the last run are reused (%d photos)", n_all)
            report_progress(0.3, "COLMAP feature_extractor: reused")
        for gid, ims in ([] if reuse else groups.items()):
            span = (0.3 * n_done / n_all, 0.3 * (n_done + len(ims)) / n_all)
            n_done += len(ims)
            lst = workdir / f"images_group{gid}.txt"
            lst.write_text("\n".join(to_colmap[i.name] for i in ims) + "\n")
            params = _camera_params(images, ims, cfg)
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
        if not reuse:
            state = {"features": feat_key}
            _write_state(state_path, state)

        # 2. matching
        ordered = [replace(im, name=to_colmap[im.name])
                   for im in sorted(images.images.values(), key=lambda i: i.name)]
        match_gpu = {("FeatureMatching.use_gpu", "SiftMatching.use_gpu"): use_gpu,
                     ("FeatureMatching.num_threads", "SiftMatching.num_threads"): threads}
        pairs, pairing = choose_pairs(ordered, image_dir, cfg, threads, db)
        pl = workdir / "match_pairs.txt"
        # the pair list separates names by spaces, so names with spaces get a stand-in while matching
        alias = alias_spaced_names(db)
        nm = [alias.get(im.name, im.name) for im in ordered]
        pl.write_text("".join(f"{nm[i]} {nm[j]}\n" for i, j in pairs))
        match_key = _key("matches", feat_key, pl.read_text(), bool(use_gpu), x.get("matches_importer"))
        try:
            if state.get("matches") == match_key:
                log.info("the matches of the last run are reused (%d pairs)", len(pairs))
                report_progress(0.6, "COLMAP matches_importer: reused")
            else:
                state.pop("matches", None)
                _write_state(state_path, state)
                r("matches_importer", {"database_path": db, "match_list_path": pl, "match_type": "pairs"},
                  match_gpu, x.get("matches_importer"), span=(0.3, 0.6))
        finally:
            restore_names(db, alias)
        verified = check_matches(db, len(ordered))
        state["matches"] = match_key
        _write_state(state_path, state)

        # 3. mapping
        sparse = workdir / "sparse"
        if sparse.exists():
            shutil.rmtree(sparse)
        sparse.mkdir()
        mapper = "global_mapper" if cfg.mapper == "global" else "mapper"
        if mapper == "global_mapper" and not r.has_command("global_mapper"):
            log.warning("this COLMAP has no global_mapper; using the incremental mapper")
            mapper = "mapper"
        # global positioning and bundle adjustment on the GPU where the COLMAP build has the GPU solvers
        # (it falls back to the CPU by itself otherwise, and the log says so)
        solver_gpu = {("GlobalMapper.gp_use_gpu",): use_gpu, ("GlobalMapper.ba_ceres_use_gpu",): use_gpu} \
            if mapper == "global_mapper" else {("Mapper.ba_use_gpu",): use_gpu}
        r(mapper, {"database_path": db, "image_path": image_dir, "output_path": sparse},
          {("Mapper.num_threads", "GlobalMapper.num_threads"): threads, **solver_gpu}, x.get(mapper),
          span=(0.6, 0.97))

        dirs = _models(sparse)
        model_dir = dirs[0]
        recons = []
        for k, d in enumerate(dirs):
            txt = workdir / ("sparse_txt" if k == 0 else f"sparse_txt_{k}")
            txt.mkdir(exist_ok=True)
            r("model_converter", {"input_path": d, "output_path": txt, "output_type": "TXT"},
              span=(0.97, 1.0) if k == 0 else (1.0, 1.0))
            model, names = read_model_txt(txt)
            names = {i: from_colmap.get(n, n) for i, n in names.items()}
            recons.append(remap_to_imageset(model, names, images))
        if len(recons) > 1:
            log.info("the photos form %d separate models: %s photos", len(recons),
                     ", ".join(str(len(m.poses)) for m in recons))
        return SfmResult(recons[0], {"colmap_model": model_dir, "pairs": int(len(pairs)), "verified_pairs": verified,
                                     "pairing": pairing,
                                     "mapper": mapper, "gpu": use_gpu, "colmap": str(r.exe),
                                     "models": len(recons)}, recons[1:])


def _camera_params(images: ImageSet, ims, cfg: SfmSection) -> str | None:
    """The starting camera of a feature group, in the parameters of ``cfg.camera_model``."""
    cam = images.cameras.get(ims[0].camera_id)
    if cam is None or cfg.camera_model not in ("OPENCV", "PINHOLE", "SIMPLE_RADIAL", "RADIAL",
                                                "SIMPLE_PINHOLE", "FULL_OPENCV"):
        return None
    from topolux.core.camera import from_brown

    return ",".join(f"{v:.6f}" for v in from_brown(cfg.camera_model, cam.brown))


def _file_sig(path: Path) -> list:
    try:
        st = Path(path).stat()
        return [st.st_size, int(st.st_mtime_ns)]
    except OSError:
        return [None, None]


def _masks_signature(masks) -> list | None:
    if masks is None:
        return None
    root = Path(masks)
    return [str(root), [[str(p.relative_to(root)), *_file_sig(p)] for p in sorted(root.rglob("*.png"))]]


def _key(*parts) -> str:
    import hashlib
    import json

    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:24]


def _read_state(path: Path) -> dict:
    import json

    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_state(path: Path, state: dict) -> None:
    import json

    Path(path).write_text(json.dumps(state))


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


def check_matches(db: Path, n_images: int) -> int | None:
    """Number of image pairs with verified matches; stops with a clear message when there are none."""
    if not Path(db).is_file() or n_images < 2:
        return None
    with closing(sqlite3.connect(db)) as con:
        try:
            (n,) = con.execute("SELECT COUNT(*) FROM two_view_geometries WHERE rows > 0").fetchone()
        except sqlite3.Error:
            return None
    if n == 0:
        raise ColmapError(f"no two of the {n_images} images could be matched; the images need to overlap "
                          "(about two thirds), be sharp and show texture. The COLMAP log has the details.")
    log.info("%d image pairs have verified matches", n)
    return int(n)


def _models(sparse: Path) -> list[Path]:
    """Model folders COLMAP wrote, the one with most photos first."""
    cands = [d for d in sparse.iterdir() if d.is_dir() and any((d / f).exists() for f in ("images.bin", "images.txt"))]
    if not cands and any((sparse / f).exists() for f in ("images.bin", "images.txt")):
        return [sparse]
    if not cands:
        raise ColmapError("COLMAP produced no model; check image overlap and the log")

    def size(d: Path) -> int:
        f = d / "images.bin" if (d / "images.bin").exists() else d / "images.txt"
        return f.stat().st_size

    return sorted(cands, key=lambda d: (-size(d), d.name))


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

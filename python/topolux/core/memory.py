"""Memory budget: how much RAM Topolux may use, and how the heavy steps stay inside it.

Every step that can need more memory than the computer has follows one policy
(see docs/memory.md):

1. **One budget.** ``[compute] max_memory_gb`` (0 = 75 % of the memory this
   process may use, which respects container and job limits) or the
   ``TOPOLUX_MAX_MEMORY_GB`` environment variable. Steps that run side by side
   share it.
2. **Estimate before allocating.** A step works out how much one piece of work
   (a band of raster rows, a tile, a chunk of points, a batch of images) needs
   and sizes the pieces with :func:`rows_for` and :func:`count_for`, so it never
   holds a whole grid or cloud when that would not fit; large outputs go to
   file-backed arrays (:func:`array`).
3. **Single precision** wherever the precision is enough (heights and
   coordinates in a local frame, weights, colours).
4. **Smaller on failure.** When a step still runs out of memory, the pipeline
   runs it again with half the budget (so its pieces halve), twice, and only
   then stops with a message that says which step, how much memory it had and
   what to change (:func:`retry_smaller`).
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

GB = 1024**3
_UNLIMITED = 1 << 60


def _cgroup_limit() -> int:
    """Memory limit of this process's control group (Linux containers, job schedulers), 0 when none."""
    if not sys.platform.startswith("linux"):
        return 0
    paths = []
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            parts = line.split(":", 2)
            if len(parts) != 3:
                continue
            ctrl, rel = parts[1], parts[2].lstrip("/")
            if ctrl == "":  # cgroup v2
                paths.append(Path("/sys/fs/cgroup") / rel / "memory.max")
            elif "memory" in ctrl.split(","):
                paths.append(Path("/sys/fs/cgroup/memory") / rel / "memory.limit_in_bytes")
    except OSError:
        pass
    paths += [Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")]
    for p in paths:
        try:
            text = p.read_text().strip()
        except OSError:
            continue
        if text and text != "max":
            try:
                v = int(text)
            except ValueError:
                continue
            if 0 < v < _UNLIMITED:
                return v
    return 0


def physical_ram() -> int:
    """Physical memory in bytes (0 when unknown)."""
    if sys.platform == "win32":
        st = _win_status()
        return int(st.ullTotalPhys) if st is not None else 0
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        return 0


def _win_status():
    class _Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    st = _Status()
    st.dwLength = ctypes.sizeof(_Status)
    try:
        ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        return None
    return st if ok else None


def total_ram() -> int:
    """Memory this process may use in bytes: the physical memory, or a lower container limit (0 when unknown)."""
    ram, cg = physical_ram(), _cgroup_limit()
    if ram and cg:
        return min(ram, cg)
    return ram or cg


def available_ram() -> int:
    """Memory free right now in bytes (0 when unknown)."""
    if sys.platform == "win32":
        st = _win_status()
        return int(st.ullAvailPhys) if st is not None else 0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                free = int(line.split()[1]) * 1024
                cap = total_ram()
                return min(free, cap) if cap else free
    except (OSError, ValueError, IndexError):
        pass
    return 0


def budget(max_memory_gb: float = 0.0) -> int:
    """Bytes Topolux may use: the setting, ``TOPOLUX_MAX_MEMORY_GB``, or 75 % of :func:`total_ram`
    (8 GB when unknown)."""
    if max_memory_gb and max_memory_gb > 0:
        return int(max_memory_gb * GB)
    env = os.environ.get("TOPOLUX_MAX_MEMORY_GB", "").strip()
    if env:
        try:
            v = float(env)
        except ValueError:
            v = 0.0
        if v > 0:
            return int(v * GB)
    ram = total_ram()
    return int(0.75 * ram) if ram else 8 * GB


def config_budget(cfg) -> int:
    return budget(getattr(cfg.compute, "max_memory_gb", 0.0))


# --- the budget of the step that is running ---------------------------------------------------------
_local = threading.local()
_default: int | None = None


def active() -> int:
    """Budget in bytes of the step running in this thread (the whole budget outside a run)."""
    b = getattr(_local, "budget", None)
    if b is not None:
        return b
    return _default if _default is not None else budget()


@contextlib.contextmanager
def limit(nbytes: int):
    """Run the block with ``nbytes`` as the budget of this thread (steps size their pieces from it)."""
    old = getattr(_local, "budget", None)
    _local.budget = max(int(nbytes), 64 * 2**20)
    try:
        yield _local.budget
    finally:
        _local.budget = old


def set_default(nbytes: int | None) -> None:
    """Budget used outside :func:`limit` (``None``: from the settings and the computer)."""
    global _default
    _default = nbytes


MIN_PIECE = 16 * 2**20


def piece(share: float = 0.25) -> int:
    """Bytes one piece of work may take: ``share`` of the active budget."""
    return max(int(active() * share), MIN_PIECE)


def count_for(item_bytes: float, share: float = 0.25, minimum: int = 1) -> int:
    """How many items of ``item_bytes`` fit in one piece."""
    return max(int(piece(share) // max(float(item_bytes), 1.0)), minimum)


def rows_for(row_bytes: float, share: float = 0.25) -> int:
    """Raster rows per band when one row takes ``row_bytes`` while it is worked on."""
    return count_for(row_bytes, share, 1)


def fits(nbytes: float, share: float = 0.5) -> bool:
    """Whether ``nbytes`` fit in ``share`` of the active budget."""
    return nbytes <= active() * share


def array(shape, dtype, path=None, fill=None, share: float = 0.25):
    """A zeroed (or ``fill``-ed) array: in memory when it fits ``share`` of the budget, else file-backed.

    ``path`` is where a file-backed array is kept (a temporary file that is
    removed with the array when not given).
    """
    dtype = np.dtype(dtype)
    shape = tuple(int(s) for s in (shape if isinstance(shape, (tuple, list)) else (shape,)))
    nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    if fits(nbytes, share) or nbytes == 0:
        out = np.empty(shape, dtype) if fill is not None else np.zeros(shape, dtype)
    else:
        if path is None:
            fd, name = tempfile.mkstemp(suffix=".npy", prefix="topolux_", dir=os.environ.get("TOPOLUX_TMP"))
            os.close(fd)
            path = Path(name)
            out = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
            _remove_later(out, path)
        else:
            out = np.lib.format.open_memmap(Path(path), mode="w+", dtype=dtype, shape=shape)
        log.debug("file-backed array %s %s (%.1f GB)", shape, dtype, nbytes / GB)
    if fill is not None:
        out.fill(fill)
    return out


def _remove_later(arr, path: Path) -> None:
    import weakref

    def _rm(p=path):
        try:
            p.unlink()
        except OSError:
            pass

    base = arr._mmap if getattr(arr, "_mmap", None) is not None else arr
    try:
        weakref.finalize(base, _rm)
    except TypeError:
        weakref.finalize(arr, _rm)


class OutOfMemory(RuntimeError):
    """A step did not fit in memory even in its smallest pieces."""


RETRIES = 2


def retry_smaller(fn, what: str, start: int | None = None, retries: int = RETRIES):
    """Call ``fn()`` within the active budget; on ``MemoryError`` call it again with half the budget,
    ``retries`` times, then raise :class:`OutOfMemory` with a message for the user."""
    b = int(start or active())
    for attempt in range(retries + 1):
        try:
            with limit(b):
                return fn()
        except MemoryError as exc:
            if attempt == retries:
                raise OutOfMemory(message(what, b, exc)) from exc
            log.warning("%s ran out of memory with %.1f GB; again in smaller pieces (%.1f GB)",
                        what, b / GB, b / 2 / GB)
            b //= 2
    raise AssertionError("unreachable")


def release() -> None:
    """Hand memory freed by a finished step back to the system.

    Python and the C library keep freed blocks for reuse; after a large step
    (dense matching, bundle adjustment) they can hold gigabytes that the next
    step, or a step running beside it, then cannot get. Collect garbage and,
    on Linux, trim the C library's heaps.
    """
    import gc

    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass


def message(what: str, nbytes: int, exc: BaseException | None = None) -> str:
    free = available_ram()
    text = (f"{what} did not fit in memory, even in smaller pieces (last budget {nbytes / GB:.1f} GB"
            + (f", {free / GB:.1f} GB free now" if free else "") + "). ")
    text += ("Close other programs, or set a lower [compute] max_memory_gb so the steps work in smaller "
             "pieces, or a coarser resolution for this step.")
    if exc is not None and str(exc):
        text += f" ({exc})"
    return text


# Bytes per point of an in-memory cloud while COPC is written: coordinates (24), quantised (12),
# records (36), octree cells, keys and order (36), sort indices (16), slack.
COPC_BYTES_PER_POINT = 140


# --- estimate of the peak memory of one run --------------------------------------------------------
# Measured on synthetic nadir blocks of 36, 144 and 400 photos (benchmarks/large_block.py,
# docs/large-data.md): alignment and bundle adjustment take about BYTES_PER_FEATURE per SIFT feature
# (a photo has about FEATURES_PER_PIXEL features per pixel of the image as it is matched, up to
# [sfm] max_num_features); the fused cloud holds about POINT_SHARE points per pixel of the images as
# the dense step matches them, at about BYTES_PER_DENSE_POINT each while it is fused and written.
# The two are added, which keeps the estimate above the measured peaks.
BASE_BYTES = int(0.5 * GB)
BYTES_PER_FEATURE = 1250
FEATURES_PER_PIXEL = 0.0054
POINT_SHARE = 0.06
BYTES_PER_DENSE_POINT = 170
SFM_IMAGE_SIZE = 3200  # [sfm] max_image_size default: features are found on photos at most this large


def dense_pixels(width: int, height: int, dense) -> int:
    """Pixels of one image as the dense step matches it (``dense`` is the ``[dense]`` section)."""
    from topolux.dense.plan import MIN_IMAGE_SIZE, PRESETS

    side = max(width, height)
    if side <= 0:
        return 0
    if dense.max_image_size:
        size = min(int(dense.max_image_size), side)
    else:
        p = PRESETS[dense.preset]
        size = min(int(round(min(p["cap"], max(MIN_IMAGE_SIZE, side * p["scale"])))), side)
    s = size / side
    return int(width * s) * int(height * s)


def features_per_image(width: int, height: int, max_features: int = 8192,
                       image_size: int = SFM_IMAGE_SIZE) -> int:
    """SIFT features one photo of this size is expected to give."""
    side = max(width, height)
    if side <= 0:
        return 0
    s = min(1.0, image_size / side)
    return int(min(max_features, FEATURES_PER_PIXEL * width * height * s * s))


def per_image_bytes(width: int, height: int, dense, max_features: int = 8192) -> int:
    """Memory one more photo of this size adds to a run."""
    return (features_per_image(width, height, max_features) * BYTES_PER_FEATURE
            + int(dense_pixels(width, height, dense) * POINT_SHARE * BYTES_PER_DENSE_POINT))


def estimate_peak(n_images: int, width: int, height: int, dense, max_features: int = 8192) -> int:
    """Rough peak memory in bytes of processing ``n_images`` photos of this size in one block."""
    return BASE_BYTES + n_images * per_image_bytes(width, height, dense, max_features)


def alignment_peak(n_images: int, width: int, height: int, max_features: int = 8192,
                   image_size: int = SFM_IMAGE_SIZE) -> int:
    """Rough peak memory in bytes of aligning and adjusting ``n_images`` photos of this size in one block:
    :func:`estimate_peak` without the dense cloud."""
    return BASE_BYTES + n_images * features_per_image(width, height, max_features, image_size) * BYTES_PER_FEATURE

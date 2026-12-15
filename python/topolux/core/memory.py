"""Memory budget: how much RAM Topolux may use (``[compute] max_memory_gb``)."""

from __future__ import annotations

import ctypes
import os
import sys

GB = 1024**3


def total_ram() -> int:
    """Physical memory in bytes (0 when unknown)."""
    if sys.platform == "win32":
        class _Status(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        st = _Status()
        st.dwLength = ctypes.sizeof(_Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
            return int(st.ullTotalPhys)
        return 0
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        return 0


def budget(max_memory_gb: float = 0.0) -> int:
    """Bytes Topolux may use: the setting, or 75 % of the physical memory (8 GB when unknown)."""
    if max_memory_gb and max_memory_gb > 0:
        return int(max_memory_gb * GB)
    ram = total_ram()
    return int(0.75 * ram) if ram else 8 * GB


def config_budget(cfg) -> int:
    return budget(getattr(cfg.compute, "max_memory_gb", 0.0))


# Bytes per point of an in-memory cloud while COPC is written: coordinates (24), quantised (12),
# records (36), octree cells, keys and order (36), sort indices (16), slack.
COPC_BYTES_PER_POINT = 140


# --- estimate of the peak memory of one run --------------------------------------------------------
# Measured on synthetic nadir blocks (benchmarks/large_block.py, docs/large-data.md): alignment and
# bundle adjustment take about BYTES_PER_IMAGE per photo (features are capped, so this does not grow
# with the megapixels); the fused cloud holds about POINT_SHARE points per pixel of the images as they
# are matched, and the steps after it (rasters, ground filter, classes, COPC) take about
# BYTES_PER_DENSE_POINT per point.
BASE_BYTES = int(0.3 * GB)
BYTES_PER_IMAGE = 14 * 2**20
POINT_SHARE = 0.06
BYTES_PER_DENSE_POINT = 600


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


def per_image_bytes(width: int, height: int, dense) -> int:
    """Memory one more photo of this size adds to a run."""
    return BYTES_PER_IMAGE + int(dense_pixels(width, height, dense) * POINT_SHARE * BYTES_PER_DENSE_POINT)


def estimate_peak(n_images: int, width: int, height: int, dense) -> int:
    """Rough peak memory in bytes of processing ``n_images`` photos of this size in one block."""
    return BASE_BYTES + n_images * per_image_bytes(width, height, dense)

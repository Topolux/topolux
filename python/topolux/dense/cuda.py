"""Census semi-global matching on NVIDIA GPUs.

The kernels (``cpp/dense/sgm_kernels.cuh``) ship as PTX next to this file and
are loaded through the CUDA driver with :mod:`ctypes`, so only the NVIDIA
driver is needed: no CUDA toolkit and no extra Python package. The CPU build
of the same kernels (:func:`topolux.accel.census_sgm`) gives the same
disparities bit for bit; before the GPU is used, a small pair is matched on
both and the GPU is left out when they differ.

Set ``TOPOLUX_CUDA=0`` to keep matching on the CPU.
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

PTX = Path(__file__).with_name("census_sgm.ptx")
DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))
_ATTR_CC_MAJOR, _ATTR_CC_MINOR = 75, 76


class CudaError(RuntimeError):
    pass


def _driver():
    if sys.platform.startswith("linux"):
        names = ["libcuda.so.1", "libcuda.so"]
    elif sys.platform == "win32":
        names = ["nvcuda.dll"]
    else:
        return None
    for n in names:
        try:
            return ctypes.CDLL(n)
        except OSError:
            continue
    return None


class CudaSgm:
    """One CUDA device with the matching kernels loaded; ``match`` is thread safe."""

    def __init__(self, device: int = 0):
        lib = _driver()
        if lib is None:
            raise CudaError("no NVIDIA driver found")
        self._lib = lib
        u64 = ctypes.c_uint64
        sigs = {
            "cuInit": [ctypes.c_uint],
            "cuDriverGetVersion": [ctypes.POINTER(ctypes.c_int)],
            "cuDeviceGetCount": [ctypes.POINTER(ctypes.c_int)],
            "cuDeviceGet": [ctypes.POINTER(ctypes.c_int), ctypes.c_int],
            "cuDeviceGetName": [ctypes.c_char_p, ctypes.c_int, ctypes.c_int],
            "cuDeviceGetAttribute": [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int],
            "cuDevicePrimaryCtxRetain": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int],
            "cuCtxSetCurrent": [ctypes.c_void_p],
            "cuCtxSynchronize": [],
            "cuModuleLoadData": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p],
            "cuModuleGetFunction": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p],
            "cuMemGetInfo_v2": [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)],
            "cuMemAlloc_v2": [ctypes.POINTER(u64), ctypes.c_size_t],
            "cuMemFree_v2": [u64],
            "cuMemcpyHtoD_v2": [u64, ctypes.c_void_p, ctypes.c_size_t],
            "cuMemcpyDtoH_v2": [ctypes.c_void_p, u64, ctypes.c_size_t],
            "cuMemsetD8_v2": [u64, ctypes.c_ubyte, ctypes.c_size_t],
            "cuLaunchKernel": [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                               ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p,
                               ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)],
        }
        for name, args in sigs.items():
            fn = getattr(lib, name)
            fn.argtypes = args
            fn.restype = ctypes.c_int
        self._call("cuInit", 0)
        ver, count = ctypes.c_int(), ctypes.c_int()
        self._call("cuDriverGetVersion", ctypes.byref(ver))
        self._call("cuDeviceGetCount", ctypes.byref(count))
        if count.value <= device:
            raise CudaError("no CUDA device")
        dev = ctypes.c_int()
        self._call("cuDeviceGet", ctypes.byref(dev), device)
        name = ctypes.create_string_buffer(256)
        self._call("cuDeviceGetName", name, 256, dev)
        cc = [ctypes.c_int(), ctypes.c_int()]
        self._call("cuDeviceGetAttribute", ctypes.byref(cc[0]), _ATTR_CC_MAJOR, dev)
        self._call("cuDeviceGetAttribute", ctypes.byref(cc[1]), _ATTR_CC_MINOR, dev)
        self.name = name.value.decode(errors="replace")
        self.compute_capability = (cc[0].value, cc[1].value)
        self.driver_version = ver.value
        self._ctx = ctypes.c_void_p()
        self._call("cuDevicePrimaryCtxRetain", ctypes.byref(self._ctx), dev)
        self._lock = threading.Lock()
        self._bufs: dict[str, tuple[int, int]] = {}
        with self._lock:
            self._current()
            mod = ctypes.c_void_p()
            self._call("cuModuleLoadData", ctypes.byref(mod), PTX.read_bytes() + b"\0")
            self._fn = {}
            for k in ("tx_census", "tx_cost_h", "tx_cost_v", "tx_aggregate", "tx_wta", "tx_wta_right", "tx_lr"):
                f = ctypes.c_void_p()
                self._call("cuModuleGetFunction", ctypes.byref(f), mod, k.encode())
                self._fn[k] = f

    # --- driver helpers ----------------------------------------------------------------------------

    def _call(self, name: str, *args) -> None:
        res = getattr(self._lib, name)(*args)
        if res != 0:
            err = ctypes.c_char_p()
            try:
                self._lib.cuGetErrorName(res, ctypes.byref(err))
                text = err.value.decode() if err.value else str(res)
            except Exception:  # noqa: BLE001
                text = str(res)
            raise CudaError(f"{name} failed: {text}")

    def _current(self) -> None:
        self._call("cuCtxSetCurrent", self._ctx)

    def free_memory(self) -> int:
        with self._lock:
            self._current()
            free, total = ctypes.c_size_t(), ctypes.c_size_t()
            self._call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
            return int(free.value)

    def _buffer(self, key: str, nbytes: int) -> int:
        ptr, size = self._bufs.get(key, (0, 0))
        if size >= nbytes:
            return ptr
        if ptr:
            self._call("cuMemFree_v2", ctypes.c_uint64(ptr))
            del self._bufs[key]
        p = ctypes.c_uint64()
        self._call("cuMemAlloc_v2", ctypes.byref(p), max(int(nbytes), 1))
        self._bufs[key] = (p.value, int(nbytes))
        return p.value

    def release(self) -> None:
        """Free the device buffers kept between pairs."""
        with self._lock:
            self._current()
            for ptr, _ in self._bufs.values():
                self._call("cuMemFree_v2", ctypes.c_uint64(ptr))
            self._bufs.clear()

    def _launch(self, name: str, n: int, block: int, *args) -> None:
        vals = []
        for a in args:
            vals.append(ctypes.c_uint64(a.value) if isinstance(a, _Ptr) else ctypes.c_int(int(a)))
        params = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in vals])
        grid = max(1, (int(n) + block - 1) // block)
        self._call("cuLaunchKernel", self._fn[name], grid, 1, 1, block, 1, 1, 0, None, params, None)

    @staticmethod
    def memory_needed(width: int, height: int, nd: int) -> int:
        n = int(width) * int(height)
        return n * (2 + 16 + 4 * int(nd) + 2 + 8)  # images, census, window costs + path sums, disparities

    # --- matching ----------------------------------------------------------------------------------

    def match(self, left: np.ndarray, right: np.ndarray, dmin: int, nd: int, p1: int = 200, p2: int = 3200,
              uniqueness: int = 10, max_diff: int = 1) -> np.ndarray:
        """Same as :func:`topolux.accel.census_sgm`, on the GPU."""
        left = np.ascontiguousarray(left, np.uint8)
        right = np.ascontiguousarray(right, np.uint8)
        if left.shape != right.shape or left.ndim != 2:
            raise ValueError("census_sgm: images differ in size")
        if not 1 <= nd <= 512:
            raise ValueError("census_sgm: nd must be in 1..512")
        if (25 * 64 + p2) * 8 > 65535 or p1 < 0 or p2 < 0:
            raise ValueError("census_sgm: penalties too large for 16-bit sums")
        h, w = left.shape
        n = w * h
        out = np.empty((h, w), np.int16)
        with self._lock:
            self._current()
            free, total = ctypes.c_size_t(), ctypes.c_size_t()
            self._call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
            held = sum(s for _, s in self._bufs.values())
            if self.memory_needed(w, h, nd) > 0.85 * (free.value + held):
                raise MemoryError(f"pair needs {self.memory_needed(w, h, nd) / 2**20:.0f} MiB of GPU memory")
            img_l, img_r = _Ptr(self._buffer("img_l", n)), _Ptr(self._buffer("img_r", n))
            cl, cr = _Ptr(self._buffer("cl", 8 * n)), _Ptr(self._buffer("cr", 8 * n))
            cost = _Ptr(self._buffer("cost", 2 * n * nd))
            cost = _Ptr(self._buffer("cost", 2 * n * nd))
            vol = _Ptr(self._buffer("sum", 2 * n * nd))
            disp = _Ptr(self._buffer("disp", 2 * n))
            dint, dright = _Ptr(self._buffer("dint", 4 * n)), _Ptr(self._buffer("dright", 4 * n))
            self._call("cuMemcpyHtoD_v2", ctypes.c_uint64(img_l.value), left.ctypes.data, n)
            self._call("cuMemcpyHtoD_v2", ctypes.c_uint64(img_r.value), right.ctypes.data, n)
            self._launch("tx_census", n, 256, img_l, w, h, cl)
            self._launch("tx_census", n, 256, img_r, w, h, cr)
            self._launch("tx_cost_h", n, 256, cl, cr, w, h, dmin, nd, vol)
            self._launch("tx_cost_v", n, 256, vol, w, h, nd, cost)
            self._call("cuMemsetD8_v2", ctypes.c_uint64(vol.value), 0, 2 * n * nd)
            for dx, dy in DIRECTIONS:
                lines = h if dy == 0 else (w if dx == 0 else w + h - 1)
                self._launch("tx_aggregate", lines, 64, cost, w, h, nd, p1, p2, dx, dy, vol)
            self._launch("tx_wta", n, 256, vol, w, h, nd, dmin, uniqueness, disp, dint)
            self._launch("tx_wta_right", n, 256, vol, w, h, nd, dmin, dright)
            self._launch("tx_lr", n, 256, w, h, dint, dright, max_diff, disp)
            self._call("cuCtxSynchronize")
            self._call("cuMemcpyDtoH_v2", out.ctypes.data, ctypes.c_uint64(disp.value), 2 * n)
        return out


class _Ptr:
    """A device pointer argument (ints are passed as C int)."""

    __slots__ = ("value",)

    def __init__(self, value: int):
        self.value = int(value)


def self_check(gpu: CudaSgm) -> bool:
    """Match a small textured pair on the GPU and the CPU; True when the disparities are the same."""
    from topolux import accel

    rng = np.random.default_rng(7)
    tex = rng.integers(0, 256, (72, 160)).astype(np.uint8)
    left, right = tex[:, 20:116].copy(), tex[:, 26:122].copy()
    right[30:40, 10:30] = 255 - right[30:40, 10:30]  # an occlusion-like patch
    for dmin, nd in ((-4, 24), (3, 40)):
        a = gpu.match(left, right, dmin, nd)
        b = accel.census_sgm(left, right, dmin, nd)
        if not np.array_equal(a, b):
            return False
    return True


_state: dict = {}
_state_lock = threading.Lock()


def get_gpu() -> CudaSgm | None:
    """The checked GPU matcher, or None (no driver, no device, ``TOPOLUX_CUDA=0`` or a failed check)."""
    with _state_lock:
        if "gpu" in _state:
            return _state["gpu"]
        gpu, reason = None, ""
        if os.environ.get("TOPOLUX_CUDA", "1") == "0":
            reason = "switched off (TOPOLUX_CUDA=0)"
        elif not PTX.exists():
            reason = "kernels missing from the installation"
        else:
            try:
                cand = CudaSgm()
                if self_check(cand):
                    gpu = cand
                    log.info("SGM on the GPU: %s (compute %d.%d)", cand.name, *cand.compute_capability)
                else:
                    reason = f"{cand.name} gave other disparities than the CPU in the start check"
                    log.warning("GPU matching left out: %s", reason)
                    cand.release()
            except (CudaError, OSError, MemoryError) as exc:
                reason = str(exc)
        _state["gpu"], _state["reason"] = gpu, reason
        return gpu


def gpu_status() -> str:
    """One line on GPU matching, for ``topolux doctor``."""
    gpu = get_gpu()
    if gpu is not None:
        return f"{gpu.name} (compute {gpu.compute_capability[0]}.{gpu.compute_capability[1]}), start check passed"
    return f"not used: {_state.get('reason') or 'no NVIDIA GPU'}"

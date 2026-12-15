"""Census SGM: the compiled core, the NumPy twin and the CUDA path must give the same disparities.

The CUDA path is checked against a fake driver that runs each kernel launch with the
NumPy stage functions, so the launch code (buffers, argument order, grid sizes, the
kernel signatures in the shipped PTX) is tested on machines without a GPU. A test on
real hardware runs where an NVIDIA GPU is present.
"""

import ctypes
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from topolux import accel
from topolux.accel import _numpy
from topolux.dense import cuda

ROOT = Path(__file__).resolve().parents[1]
native = pytest.mark.skipif(not accel.native_available(), reason="compiled core not built")


def _pair(h=60, w=90, shift=7, seed=3):
    rng = np.random.default_rng(seed)
    tex = rng.integers(0, 256, (h, w + 40)).astype(np.uint8)
    left, right = tex[:, 20:20 + w].copy(), tex[:, 20 + shift:20 + shift + w].copy()
    right[20:30, 10:25] = 255 - right[20:30, 10:25]
    return left, right


# --- CPU: compiled core against the NumPy twin --------------------------------------------------


@native
@pytest.mark.parametrize("dmin,nd,uniq,maxd", [(-4, 24, 10, 1), (3, 40, 5, 2), (0, 16, 0, 0)])
def test_census_sgm_native_matches_numpy(dmin, nd, uniq, maxd):
    from topolux import _core

    left, right = _pair()
    a = _core.census_sgm(left, right, dmin, nd, 200, 3200, uniq, maxd)
    b = _numpy.census_sgm(left, right, dmin, nd, 200, 3200, uniq, maxd)
    assert a.dtype == np.int16 and np.array_equal(a, b)


def test_census_sgm_finds_shift():
    left, right = _pair(shift=7)
    d = accel.census_sgm(left, right, 0, 16)
    ok = d != -32768
    assert ok.mean() > 0.6
    assert np.median(d[ok]) == 7 * 16


def test_census_sgm_rejects_bad_input():
    left, right = _pair()
    with pytest.raises(ValueError):
        _numpy.census_sgm(left, right, 0, 600, 200, 3200, 10, 1)
    with pytest.raises(ValueError):
        _numpy.census_sgm(left, right, 0, 16, 200, 7000, 10, 1)


def test_census_matches_opencv_accuracy():
    """On a textured pair with known disparity, census SGM is as accurate as OpenCV's SGBM."""
    pytest.importorskip("cv2")
    from topolux.dense.sgm import census_disparity, sgbm_disparity
    from topolux.sample import fbm

    h, w = (240, 320) if accel.using_native() else (120, 160)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    s = w / 640

    def field(x, y):
        return (20 + 6 * np.sin(x / (90 * s)) + 4 * np.cos(y / (70 * s))) * s

    def tex(x, y):
        return np.clip(128 + 90 * fbm(x, y, (60.0, 15.0, 5.0, 2.0), 3), 0, 255)

    rng = np.random.default_rng(0)
    left = np.clip(tex(xx, yy) + rng.normal(0, 2, xx.shape), 0, 255).astype(np.uint8)
    right = np.clip(tex(xx + field(xx, yy), yy) * 0.9 + 15 + rng.normal(0, 2, xx.shape), 0, 255).astype(np.uint8)
    xp = xx.copy()
    for _ in range(20):
        xp = xx - field(xp, yy)
    truth = xx - xp
    inner = np.zeros((h, w), bool)
    inner[8:-8, int(40 * s) + 8:-8] = True

    def score(d):
        ok = np.isfinite(d) & inner
        return ok.sum() / inner.sum(), np.mean(np.abs(d - truth)[ok] < 1)

    lo, hi = 5 * s, 35 * s
    valid_cv, within_cv = score(sgbm_disparity(left, right, lo, hi, 5))
    valid_c, within_c = score(census_disparity(left, right, lo, hi))
    assert valid_c > valid_cv - 0.03
    assert within_c > within_cv - 0.01


# --- CUDA: shipped PTX ---------------------------------------------------------------------------


def _ptx_entries(text: str) -> dict[str, list[str]]:
    out = {}
    for m in re.finditer(r"\.visible \.entry (\w+)\(([^)]*)\)", text):
        out[m.group(1)] = re.findall(r"\.param \.(u64|u32|s32)", m.group(2))
    return out


def test_ptx_ships_all_kernels():
    entries = _ptx_entries(cuda.PTX.read_text())
    assert set(entries) == {"tx_census", "tx_cost_h", "tx_cost_v", "tx_aggregate", "tx_wta", "tx_wta_right", "tx_lr"}
    assert ".target sm_52" in cuda.PTX.read_text()


def test_ptx_is_up_to_date():
    pytest.importorskip("nvidia.cuda_nvrtc")
    res = subprocess.run([sys.executable, str(ROOT / "tools" / "build_ptx.py"), "--check"],  # noqa: S603
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr


# --- CUDA: fake driver ---------------------------------------------------------------------------


def _val(x):
    if isinstance(x, (int, np.integer)):
        return int(x)
    if hasattr(x, "_obj"):  # byref
        return x._obj
    return x.value if x.value is not None else 0


class _Fn:
    def __init__(self, fn):
        self.fn, self.argtypes, self.restype = fn, None, None

    def __call__(self, *args):
        return self.fn(*args)


class FakeDriver:
    """Enough of the CUDA driver API for :class:`topolux.dense.cuda.CudaSgm`, kernels run in NumPy."""

    def __init__(self, free=1 << 30, broken=None):
        self.free, self.broken = free, broken
        self.mem: dict[int, np.ndarray] = {}
        self.sigs: dict[str, list[str]] = {}
        self.fns: dict[int, str] = {}
        self.launches: list[str] = []

    def __getattr__(self, name):
        meth = getattr(type(self), "_" + name, None)
        if meth is None:
            raise AttributeError(name)
        return _Fn(lambda *a: meth(self, *a) or 0)

    def _cuInit(self, flags):
        pass

    def _cuDriverGetVersion(self, ref):
        _val(ref).value = 12040

    def _cuDeviceGetCount(self, ref):
        _val(ref).value = 1

    def _cuDeviceGet(self, ref, i):
        _val(ref).value = 0

    def _cuDeviceGetName(self, buf, n, dev):
        buf.value = b"Fake GPU"

    def _cuDeviceGetAttribute(self, ref, attr, dev):
        _val(ref).value = {75: 8, 76: 9}[attr]

    def _cuDevicePrimaryCtxRetain(self, ref, dev):
        _val(ref).value = 1

    def _cuCtxSetCurrent(self, ctx):
        pass

    def _cuCtxSynchronize(self):
        pass

    def _cuModuleLoadData(self, ref, data):
        self.sigs = _ptx_entries(bytes(data).rstrip(b"\0").decode())
        _val(ref).value = 1

    def _cuModuleGetFunction(self, ref, mod, name):
        h = len(self.fns) + 100
        self.fns[h] = name.decode()
        _val(ref).value = h

    def _cuMemGetInfo_v2(self, free, total):
        _val(free).value, _val(total).value = self.free, self.free * 2

    def _cuMemAlloc_v2(self, ref, n):
        buf = np.zeros(int(n) + 8, np.uint8)
        addr = buf.ctypes.data
        self.mem[addr] = buf
        _val(ref).value = addr

    def _cuMemFree_v2(self, ptr):
        del self.mem[_val(ptr)]

    def _cuMemcpyHtoD_v2(self, dst, src, n):
        assert _val(dst) in self.mem
        ctypes.memmove(_val(dst), _val(src), int(n))

    def _cuMemcpyDtoH_v2(self, dst, src, n):
        assert _val(src) in self.mem
        ctypes.memmove(_val(dst), _val(src), int(n))

    def _cuMemsetD8_v2(self, dst, v, n):
        self.mem[_val(dst)][:int(n)] = _val(v)

    def _cuLaunchKernel(self, fn, gx, gy, gz, bx, by, bz, shm, stream, params, extra):
        name = self.fns[_val(fn)]
        sig = self.sigs[name]
        assert len(params) == len(sig), name
        args = [ctypes.c_uint64.from_address(p).value if t == "u64" else ctypes.c_int32.from_address(p).value
                for p, t in zip(params, sig)]
        self.launches.append(name)
        getattr(self, "k_" + name)(int(gx) * int(bx), *args)

    def view(self, ptr, dtype, shape):
        n = int(np.prod(shape))
        return self.mem[ptr].view(np.uint8)[:n * np.dtype(dtype).itemsize].view(dtype).reshape(shape)

    # kernels: n threads launched, then the kernel's own arguments

    def k_tx_census(self, n, img, w, h, out):
        assert n >= w * h
        self.view(out, np.uint64, (h, w))[:] = _numpy.census(self.view(img, np.uint8, (h, w)))

    def k_tx_cost_h(self, n, cl, cr, w, h, dmin, nd, tmp):
        assert n >= w * h
        raw = _numpy.sgm_costs(self.view(cl, np.uint64, (h, w)), self.view(cr, np.uint64, (h, w)), dmin, nd, box=0)
        p = np.pad(raw, ((0, 0), (2, 2), (0, 0)), mode="edge")
        self.view(tmp, np.uint16, (h, w, nd))[:] = sum(p[:, k:k + w] for k in range(5))

    def k_tx_cost_v(self, n, tmp, w, h, nd, cost):
        assert n >= w * h
        p = np.pad(self.view(tmp, np.uint16, (h, w, nd)).astype(np.int32), ((2, 2), (0, 0), (0, 0)), mode="edge")
        self.view(cost, np.uint16, (h, w, nd))[:] = sum(p[k:k + h] for k in range(5))

    def k_tx_aggregate(self, n, cost, w, h, nd, p1, p2, dx, dy, total):
        assert n >= (h if dy == 0 else w if dx == 0 else w + h - 1)
        if self.broken == (dx, dy):
            return
        c = self.view(cost, np.uint16, (h, w, nd)).astype(np.int32)
        self.view(total, np.uint16, (h, w, nd))[:] += _numpy.sgm_direction(c, dx, dy, p1, p2).astype(np.uint16)

    def k_tx_wta(self, n, total, w, h, nd, dmin, uniq, disp, dint):
        assert n >= w * h
        d16, di = _numpy.sgm_wta(self.view(total, np.uint16, (h, w, nd)).astype(np.int32), dmin, uniq)
        self.view(disp, np.int16, (h, w))[:] = d16
        self.view(dint, np.int32, (h, w))[:] = di

    def k_tx_wta_right(self, n, total, w, h, nd, dmin, dright):
        assert n >= w * h
        self.view(dright, np.int32, (h, w))[:] = _numpy.sgm_wta_right(
            self.view(total, np.uint16, (h, w, nd)).astype(np.int32), dmin)

    def k_tx_lr(self, n, w, h, dint, dright, maxd, disp):
        assert n >= w * h
        d = self.view(disp, np.int16, (h, w))
        d[:] = _numpy.sgm_lr(d.astype(np.int32), self.view(dint, np.int32, (h, w)),
                             self.view(dright, np.int32, (h, w)), maxd)


@pytest.fixture
def fake(monkeypatch):
    drv = FakeDriver()
    monkeypatch.setattr(cuda, "_driver", lambda: drv)
    monkeypatch.setattr(cuda, "_state", {})
    monkeypatch.delenv("TOPOLUX_CUDA", raising=False)
    return drv


def test_fake_gpu_matches_cpu(fake):
    gpu = cuda.CudaSgm()
    assert gpu.name == "Fake GPU" and gpu.compute_capability == (8, 9)
    left, right = _pair()
    for dmin, nd in ((-4, 24), (3, 40)):
        assert np.array_equal(gpu.match(left, right, dmin, nd), accel.census_sgm(left, right, dmin, nd))
    assert fake.launches.count("tx_aggregate") == 16
    gpu.release()
    assert not fake.mem


def test_get_gpu_runs_start_check(fake):
    gpu = cuda.get_gpu()
    assert gpu is not None and cuda.get_gpu() is gpu
    assert "Fake GPU" in cuda.gpu_status()
    from topolux.dense.sgm import pick_matcher

    assert pick_matcher("auto") == ("census-gpu", gpu)
    assert pick_matcher("opencv") == ("opencv", None)


def test_get_gpu_drops_gpu_that_disagrees(fake):
    fake.broken = (1, 1)
    assert cuda.get_gpu() is None
    assert "other disparities" in cuda.gpu_status()
    from topolux.dense.sgm import pick_matcher

    assert pick_matcher("auto") == ("opencv", None)
    assert pick_matcher("census") == ("census-cpu", None)


def test_gpu_switched_off(fake, monkeypatch):
    monkeypatch.setenv("TOPOLUX_CUDA", "0")
    assert cuda.get_gpu() is None
    assert "TOPOLUX_CUDA=0" in cuda.gpu_status()


def test_gpu_too_small_raises_memory_error(fake):
    gpu = cuda.CudaSgm()
    fake.free = 1000
    left, right = _pair()
    with pytest.raises(MemoryError):
        gpu.match(left, right, 0, 64)


def test_no_driver(monkeypatch):
    monkeypatch.setattr(cuda, "_driver", lambda: None)
    monkeypatch.setattr(cuda, "_state", {})
    monkeypatch.delenv("TOPOLUX_CUDA", raising=False)
    assert cuda.get_gpu() is None
    assert "no NVIDIA driver" in cuda.gpu_status()


# --- CUDA: real hardware -------------------------------------------------------------------------


def _real_gpu():
    try:
        return cuda.CudaSgm()
    except Exception:  # noqa: BLE001
        return None


@pytest.mark.skipif(cuda._driver() is None, reason="no NVIDIA driver")
def test_real_gpu_matches_cpu():
    gpu = _real_gpu()
    if gpu is None:
        pytest.skip("no usable CUDA device")
    left, right = _pair(h=120, w=200)
    for dmin, nd in ((-4, 24), (3, 64)):
        assert np.array_equal(gpu.match(left, right, dmin, nd), accel.census_sgm(left, right, dmin, nd))
    gpu.release()

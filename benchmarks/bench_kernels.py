"""Time the compiled kernels against the NumPy versions.

    python benchmarks/bench_kernels.py [--points 5000000]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from topolux import accel
from topolux.accel import _numpy


def timed(fn, *args, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(*args)
        best = min(best, time.perf_counter() - t0)
    return best


def _ortho_case(g: int):
    """A nadir view of a ``g`` x ``g`` DSM at 0.1 m with a 3000 x 2000 image."""
    rng = np.random.default_rng(1)
    dsm = (rng.normal(0, 0.3, (g, g)) + 10).astype(np.float32)
    dsm[g // 3 : g // 2, g // 3 : g // 2] += 15.0
    image = rng.integers(0, 255, (2000, 3000, 3), dtype=np.uint8)
    R = np.diag([1.0, -1.0, -1.0])
    C = np.array([g * 0.05, g * 0.05, 120.0])
    brown = np.array([3000.0, 3000.0, 1500.0, 1000.0, -0.02, 0.005, 0, 0, 0, 0, 0, 0])
    return dsm, 0.0, g * 0.1, 0.1, brown, R, -R @ C, image


def _ortho(mod, case):
    dsm = case[0]
    best = np.full(dsm.shape, np.inf, np.float32)
    wsum = np.zeros(dsm.shape, np.float32)
    acc = np.zeros(dsm.shape + (3,), np.float32)
    return mod.ortho_accumulate(*case, best, wsum, acc, 0.02, 0.05, True, 1.5, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, default=5_000_000)
    ap.add_argument("--grid", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    n, g = a.points, a.grid
    xyz = rng.uniform([0, 0, 0], [g, g, 50], (n, 3))
    rows = [("rasterize max", "rasterize", (xyz, 0.0, float(g), 1.0, g, g, "max"))]
    grid, _ = _numpy.rasterize(xyz, 0.0, float(g), 1.0, g, g, "max")
    rows.append(("minmax_filter 10", "minmax_filter", (grid, 10, True)))
    grid[rng.random(grid.shape) < 0.3] = np.nan
    rows.append(("fill_nodata 8", "fill_nodata", (grid, 8)))
    case = _ortho_case(g)
    native = None
    if accel.native_available():
        from topolux import _core as native
    print(f"{'kernel':18s} {'numpy s':>9s} {'native s':>9s} {'speed-up':>8s}")
    for name, fn, args in rows + [("ortho_accumulate", None, case)]:
        if fn is None:
            t_np = timed(_ortho, _numpy, args)
            t_nat = timed(_ortho, native, args) if native else None
        else:
            t_np = timed(getattr(_numpy, fn), *args)
            t_nat = timed(getattr(native, fn), *args) if native else None
        sp = f"{t_np / t_nat:8.1f}" if t_nat else "       -"
        nat = f"{t_nat:9.3f}" if t_nat else "        -"
        print(f"{name:18s} {t_np:9.3f} {nat} {sp}")


if __name__ == "__main__":
    main()

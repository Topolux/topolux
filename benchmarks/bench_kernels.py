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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, default=5_000_000)
    ap.add_argument("--grid", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    n, g = a.points, a.grid
    xyz = rng.uniform([0, 0, 0], [g, g, 50], (n, 3))
    rows = [("rasterize max", (_numpy.rasterize, (xyz, 0.0, float(g), 1.0, g, g, "max")))]
    grid, _ = _numpy.rasterize(xyz, 0.0, float(g), 1.0, g, g, "max")
    grid[rng.random(grid.shape) < 0.3] = np.nan
    rows.append(("fill_nodata 8", (_numpy.fill_nodata, (grid, 8))))
    print(f"{'kernel':16s} {'numpy s':>9s} {'native s':>9s} {'speed-up':>8s}")
    for name, (fn, args) in rows:
        t_np = timed(fn, *args)
        t_nat = None
        if accel.native_available():
            from topolux import _core

            t_nat = timed(getattr(_core, fn.__name__), *args)
        sp = f"{t_np / t_nat:8.1f}" if t_nat else "       -"
        nat = f"{t_nat:9.3f}" if t_nat else "        -"
        print(f"{name:16s} {t_np:9.3f} {nat} {sp}")


if __name__ == "__main__":
    main()

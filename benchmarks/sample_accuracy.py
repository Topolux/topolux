"""Accuracy of a run on the sample survey against its ground truth.

    topolux sample demo && topolux run -c demo
    python benchmarks/sample_accuracy.py demo

Prints camera centre errors (adjusted vs true), check point residuals,
the DSM against the true surface, and stage times.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from topolux.core.model import Reconstruction
from topolux.raster import read_geotiff


def rmse(a):
    return float(np.sqrt(np.mean(np.square(a))))


def cameras(root: Path, out: Path) -> dict:
    truth = {}
    with open(root / "truth/cameras.csv") as fh:
        for r in csv.DictReader(fh):
            truth[r["image"]] = np.array([float(r["x"]), float(r["y"]), float(r["z"])])
    rec = Reconstruction.load(out / "adjust/model")
    off = np.asarray(rec.frame.offset)
    d = np.array([rec.poses[i].center + off - truth[im.name]
                  for i, im in rec.images.items() if i in rec.poses and im.name in truth])
    return {"n": len(d), "rmse_xy": rmse(np.hypot(d[:, 0], d[:, 1])), "rmse_z": rmse(d[:, 2])}


def checkpoints(out: Path) -> dict:
    acc = json.loads((out / "adjust/accuracy.json").read_text())
    s = acc.get("cp_stats", {})
    return {k: s[k] for k in ("n", "rmse_xy", "rmse_z") if k in s}


def dsm(root: Path, out: Path) -> dict:
    a, ga = read_geotiff(out / "dsm/dsm.tif")
    b, gb = read_geotiff(root / "truth/dsm.tif")
    ys, xs = np.nonzero(a != ga.nodata)
    x = ga.x_left + (xs + 0.5) * ga.res
    y = ga.y_top - (ys + 0.5) * ga.res
    j = np.floor((x - gb.x_left) / gb.res).astype(int)
    i = np.floor((gb.y_top - y) / gb.res).astype(int)
    ok = (i >= 0) & (i < b.shape[0]) & (j >= 0) & (j < b.shape[1])
    ta = b[i[ok], j[ok]]
    d = a[ys[ok], xs[ok]] - ta
    d = d[(ta != gb.nodata) & np.isfinite(d)]
    med = float(np.median(d))
    return {"cells": int(d.size), "median": med, "nmad": float(1.4826 * np.median(np.abs(d - med))),
            "p90_abs": float(np.percentile(np.abs(d), 90))}


def main(argv=None) -> int:
    root = Path((argv or sys.argv[1:] or ["topolux_sample"])[0])
    out = root / "topolux_out"
    info = json.loads((root / "truth/info.json").read_text())
    times = {k: v.get("seconds") for k, v in json.loads((out / "manifest.json").read_text())["stages"].items()}
    res = {"images": info["images"], "gsd_m": info["gsd_m"], "cameras": cameras(root, out),
           "check_points": checkpoints(out), "dsm": dsm(root, out), "seconds": times,
           "total_seconds": round(sum(t or 0 for t in times.values()), 1)}
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

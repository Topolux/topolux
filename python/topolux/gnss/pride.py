"""PRIDE PPP-AR (Wuhan University) as a GNSS solver plugin.

PRIDE PPP-AR is GPL-3.0, so it runs as a separate program (``pdp3``) and
Topolux only reads its result files. It computes a precise point
positioning solution with ambiguity resolution from one receiver's RINEX
observations, without a base station; precise products are downloaded by
``pdp3`` unless a configuration file points to local ones.

The kinematic result ``kin_YYYYDOY_SITE`` lists, after ``END OF HEADER``,
one epoch per line: modified Julian day, seconds of day (GPS time), ECEF
X Y Z (m), latitude, longitude, height, number of satellites and PDOP.
The reader uses the ECEF coordinates and skips lines it cannot parse.
"""

from __future__ import annotations

import logging
import re
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from topolux.core.events import report_progress
from topolux.core.registry import GNSS_SOLVERS
from topolux.georef.crs import ecef_to_geodetic
from topolux.gnss import GnssJob, SolverCaps
from topolux.gnss.process import GnssError, RunFn, run_process
from topolux.gnss.trajectory import GPS_UTC_LEAP_S, Trajectory

log = logging.getLogger(__name__)

MJD_UNIX0 = 40587  # MJD of 1970-01-01
_NUM = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eEdD][-+]?\d+)?$")


def read_kin(path: Path, leap_s: float = GPS_UTC_LEAP_S) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Times (UTC unix s), ECEF XYZ (m) and satellite counts of a PRIDE ``kin`` file."""
    times, xyz, nsat = [], [], []
    in_body = False
    for line in Path(path).read_text(errors="ignore").splitlines():
        if not in_body:
            in_body = "END OF HEADER" in line
            continue
        nums = [float(t.replace("D", "E").replace("d", "e")) for t in line.split() if _NUM.match(t)]
        if len(nums) < 5:
            continue
        mjd, sod, p = nums[0], nums[1], np.array(nums[2:5])
        r = float(np.linalg.norm(p))
        if not (6.2e6 < r < 6.5e6) or not (0 <= sod <= 86401):
            continue
        times.append((mjd - MJD_UNIX0) * 86400.0 + sod - leap_s)
        xyz.append(p)
        nsat.append(int(nums[8]) if len(nums) > 8 else 0)
    if not in_body:
        raise GnssError(f"{path}: no END OF HEADER line; not a PRIDE PPP-AR kin file")
    return np.array(times), np.array(xyz).reshape(-1, 3), np.array(nsat, int)


def _arg_path(p) -> str:
    """A path as pdp3 takes it; on Windows pdp3 runs under bash, which wants forward slashes."""
    return str(p).replace("\\", "/") if sys.platform == "win32" else str(p)


def _report_download(done: int, total: int | None) -> None:
    mb = done / 1e6
    if total:
        report_progress(done / total, f"Downloading PRIDE PPP-AR: {mb:.0f} of {total / 1e6:.0f} MB")
    else:
        report_progress(None, f"Downloading PRIDE PPP-AR: {mb:.0f} MB")


@GNSS_SOLVERS.register("pride_pppar")
class PridePppAr:
    """``pdp3`` in kinematic mode; one trajectory per rover RINEX file."""

    name = "pride_pppar"

    def __init__(self, executable: str = "pdp3", run: RunFn | None = None):
        self.executable = executable
        self._run = run

    def capabilities(self) -> SolverCaps:
        return SolverCaps(modes=("kinematic",), ambiguity_resolution=True, systems=("G", "R", "E", "C", "J"))

    def command(self, job: GnssJob, obs: Path) -> list[str]:
        args = [self.executable, "-m", "K"]
        cfg = job.options.get("config")
        if cfg:
            args += ["-cfg", _arg_path(cfg)]
        if job.options.get("float_only"):
            args.append("-f")
        args += [str(a) for a in job.options.get("extra_args", [])]
        return args + [_arg_path(obs)]

    def solve(self, job: GnssJob) -> Trajectory:
        if job.mode != "kinematic":
            raise GnssError("the PRIDE PPP-AR plugin handles kinematic processing only")
        if job.base_obs is not None:
            log.info("PRIDE PPP-AR is a single-receiver solution; the base station file is not used")
        work = job.output_dir / "pride"
        data = work / "data"
        data.mkdir(parents=True, exist_ok=True)
        # pdp3 expects the broadcast ephemeris next to the observation file
        obs = data / Path(job.rover_obs).name
        for src in [job.rover_obs, *job.nav]:
            dst = data / Path(src).name
            if not dst.exists():
                shutil.copy2(src, dst)
        if self._run is None:
            from topolux.gnss import install

            try:
                found = install.ensure_pride(self.executable, progress=_report_download)
            except install.InstallError as exc:
                raise GnssError(f"PRIDE PPP-AR could not be installed: {exc}") from exc
            if found is None:
                raise GnssError(f"pdp3 not found; {install.manual_hint()} or set gnss.executable")
            if found.config is not None and not job.options.get("config"):
                job = replace(job, options={**job.options, "config": found.config})
            args = self.command(job, obs)
            args[:1] = found.prefix
            code = run_process(args, work, job.output_dir / "pride.log", env=found.env())
        else:
            args = self.command(job, obs)
            code = self._run(args, work)
        if code != 0:
            raise GnssError(f"pdp3 failed (exit {code}); see {job.output_dir / 'pride.log'}")
        kins = sorted(p for p in work.rglob("kin_*") if p.is_file())
        if not kins:
            raise GnssError(f"pdp3 wrote no kin_ result file under {work}")
        parts = [read_kin(k) for k in kins]
        t = np.concatenate([p[0] for p in parts])
        xyz = np.concatenate([p[1] for p in parts])
        if len(t) == 0:
            raise GnssError(f"no epochs in {', '.join(map(str, kins))}")
        llh = ecef_to_geodetic(xyz)
        sh, sv = job.options.get("sigma_h", 0.03), job.options.get("sigma_v", 0.06)
        sigma = np.tile([sh, sh, sv], (len(t), 1))
        quality = np.full(len(t), 2 if job.options.get("float_only") else 1)
        meta = {"solver": self.name, "files": [k.name for k in kins],
                "satellites_median": float(np.median(np.concatenate([p[2] for p in parts])))}
        return Trajectory(t, llh, "EPSG:4979", sigma, quality, meta)

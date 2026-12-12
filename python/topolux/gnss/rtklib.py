"""RTKLIB ``rnx2rtkp`` (BSD-2-Clause) as a GNSS solver plugin.

Kinematic relative positioning against a base station (PPK), or
precise point positioning with precise orbits and clocks. The result is
read from the ``.pos`` file with geodetic coordinates.
"""

from __future__ import annotations

from pathlib import Path

from topolux.core.registry import GNSS_SOLVERS
from topolux.gnss import GnssJob, SolverCaps
from topolux.gnss.process import GnssError, RunFn, find_executable, run_process
from topolux.gnss.trajectory import Trajectory
from topolux.io.positions import read_rtklib_pos

_MODES = {"spp": "0", "relative": "2", "ppp": "7"}  # rnx2rtkp -p: single, kinematic, ppp-kinematic


@GNSS_SOLVERS.register("rtklib")
class Rnx2Rtkp:
    name = "rtklib"

    def __init__(self, executable: str = "rnx2rtkp", run: RunFn | None = None):
        self.executable = executable
        self._run = run

    def capabilities(self) -> SolverCaps:
        return SolverCaps(modes=("kinematic",), ambiguity_resolution=True, systems=("G", "R", "E", "C", "J"),
                          relative=True)

    def command(self, job: GnssJob, out: Path) -> list[str]:
        args = [self.executable]
        cfg = job.options.get("config")
        if cfg:
            args += ["-k", str(cfg)]
        else:
            args += ["-p", _MODES[job.solution]]
        args += [str(a) for a in job.options.get("extra_args", [])]
        args += ["-o", str(out), str(job.rover_obs)]
        if job.solution == "relative":
            if job.base_obs is None:
                raise GnssError("relative (PPK) processing needs gnss.base_obs")
            args.append(str(job.base_obs))
        args += [str(p) for p in [*job.nav, *job.products]]
        return args

    def solve(self, job: GnssJob) -> Trajectory:
        if job.mode != "kinematic":
            raise GnssError("the RTKLIB plugin handles kinematic processing only")
        job.output_dir.mkdir(parents=True, exist_ok=True)
        out = job.output_dir / "rtklib.pos"
        args = self.command(job, out)
        if self._run is None:
            args[0] = find_executable(args[0], "install RTKLIB (rnx2rtkp) or set gnss.executable")
            code = run_process(args, job.output_dir, job.output_dir / "rtklib.log")
        else:
            code = self._run(args, job.output_dir)
        if code != 0 or not out.exists():
            raise GnssError(f"rnx2rtkp failed (exit {code}); see {job.output_dir / 'rtklib.log'}")
        traj = read_rtklib_pos(out)
        traj.meta.update({"solver": self.name, "solution": job.solution})
        return traj

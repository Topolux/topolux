"""A GNSS solver that calls a Python function.

For solvers written in Python that do not ship their own entry point::

    [gnss]
    solver = "python"
    function = "mypkg.ppp:solve"   # solve(job: GnssJob) -> Trajectory

A package can instead register a solver class in the ``topolux.gnss_solvers``
entry-point group and be selected by its name.
"""

from __future__ import annotations

import importlib

from topolux.core.registry import GNSS_SOLVERS
from topolux.gnss import GnssJob, SolverCaps
from topolux.gnss.process import GnssError
from topolux.gnss.trajectory import Trajectory


def load_function(spec: str):
    module, _, attr = spec.partition(":")
    if not module or not attr:
        raise GnssError(f"gnss.function must look like 'package.module:function', got {spec!r}")
    obj = importlib.import_module(module)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


@GNSS_SOLVERS.register("python")
class PythonFunctionSolver:
    name = "python"

    def __init__(self, function: str | None = None, **_):
        self.function = function

    def capabilities(self) -> SolverCaps:
        return SolverCaps(modes=("kinematic", "static"))

    def solve(self, job: GnssJob) -> Trajectory:
        if not self.function:
            raise GnssError("gnss.solver = \"python\" needs gnss.function")
        result = load_function(self.function)(job)
        if not isinstance(result, Trajectory):
            raise GnssError(f"{self.function} returned {type(result).__name__}, not a Trajectory")
        return result

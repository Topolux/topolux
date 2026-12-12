"""GNSS solver plugin interface for direct georeferencing.

Solvers (PRIDE PPP-AR, pygnsslab, ...) are added in a later phase as
plugins in the ``topolux.gnss_solvers`` registry. A solver turns a
:class:`GnssJob` into a :class:`~topolux.gnss.trajectory.Trajectory`.
Solvers under a copyleft license run as a separate process; their code is
never linked into Topolux.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from topolux.gnss.trajectory import Trajectory


@dataclass
class SolverCaps:
    modes: tuple[str, ...] = ("kinematic",)
    ambiguity_resolution: bool = False
    systems: tuple[str, ...] = ("G",)
    relative: bool = False


@dataclass
class GnssJob:
    rover_obs: Path
    output_dir: Path
    base_obs: Path | None = None
    nav: list[Path] = field(default_factory=list)
    products: list[Path] = field(default_factory=list)  # SP3, CLK, BIA, ERP ...
    antex: Path | None = None
    mode: Literal["static", "kinematic"] = "kinematic"
    solution: Literal["ppp", "relative", "spp"] = "ppp"
    interval_s: float | None = None
    options: dict = field(default_factory=dict)


@runtime_checkable
class GnssSolver(Protocol):
    name: str

    def capabilities(self) -> SolverCaps: ...

    def solve(self, job: GnssJob) -> Trajectory: ...


__all__ = ["GnssJob", "GnssSolver", "SolverCaps", "Trajectory"]

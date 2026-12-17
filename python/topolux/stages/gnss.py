"""GNSS stage: camera positions from raw receiver data (direct georeferencing).

Runs the solver chosen in ``[gnss]`` (PRIDE PPP-AR, RTKLIB, a Python
function or a plugin) on the aircraft's RINEX observations. With exposure
event files (DJI ``Timestamp.MRK``) the trajectory is interpolated at each
exposure and the antenna-to-camera offset is applied; without them the
import stage matches images to the trajectory by their EXIF time.

Event files alone, with no ``rover_obs``, give the real-time positions of
the events with the offsets applied.
"""

from __future__ import annotations

import csv
import inspect
import logging
from pathlib import Path

import numpy as np

from topolux.core.pipeline import BaseStage, PipelineError
from topolux.core.registry import GNSS_SOLVERS, STAGES
from topolux.gnss import GnssJob, pride, pyfunc, rtklib  # noqa: F401  (register built-in solvers)
from topolux.gnss.events import assign_images, camera_positions, read_mrk
from topolux.gnss.trajectory import Trajectory
from topolux.stages._util import file_signature, write_json
from topolux.stages.importer import image_names, project_images

log = logging.getLogger(__name__)


def make_solver(name: str, executable: str | None = None, function: str | None = None):
    cls = GNSS_SOLVERS.get(name)
    if not inspect.isclass(cls):
        return cls  # an instance registered by a plugin
    params = inspect.signature(cls).parameters
    kw = {k: v for k, v in (("executable", executable), ("function", function)) if v is not None and k in params}
    return cls(**kw)


def write_trajectory(path: Path, traj: Trajectory) -> None:
    sig = traj.sigma if traj.sigma is not None else np.full((len(traj), 3), np.nan)
    q = traj.quality if traj.quality is not None else np.zeros(len(traj), int)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time", "lat", "lon", "h", "std_e", "std_n", "std_u", "q"])
        for t, (la, lo, h), (se, sn, su), qq in zip(traj.times, traj.coords, sig, q):
            w.writerow([f"{t:.4f}", f"{la:.10f}", f"{lo:.10f}", f"{h:.4f}", f"{se:.4f}", f"{sn:.4f}", f"{su:.4f}",
                        int(qq)])


def write_cameras(path: Path, rows) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "lat", "lon", "h", "std_e", "std_n", "std_u"])
        for name, (la, lo, h), (se, sn, su) in rows:
            w.writerow([name, f"{la:.10f}", f"{lo:.10f}", f"{h:.4f}", f"{se:.4f}", f"{sn:.4f}", f"{su:.4f}"])


@STAGES.register("gnss")
class GnssStage(BaseStage):
    name = "gnss"
    version = "1"
    provides = ("gnss_positions",)
    config_sections = ("gnss", "project")

    def enabled(self, cfg) -> bool:
        return cfg.positions.source == "gnss"

    def input_signature(self, cfg):
        g = cfg.gnss
        files = [g.rover_obs, g.base_obs, g.antex, g.config, *g.nav, *g.products, *g.events]
        return file_signature(*(cfg.resolve(f) for f in files if f is not None))

    def check(self, cfg) -> list[str]:
        g = cfg.gnss
        files = [g.rover_obs, g.base_obs, g.antex, g.config, *g.nav, *g.products, *g.events]
        return [f"{cfg.resolve(f)} does not exist" for f in files
                if f is not None and "*" not in str(f) and not cfg.resolve(f).exists()]

    def run(self, ctx):
        cfg = ctx.config
        g = cfg.gnss
        out = ctx.stage_dir(self.name)
        if g.rover_obs is None and not g.events:
            raise PipelineError("positions.source is \"gnss\" but neither gnss.rover_obs nor gnss.events is set")
        metrics: dict = {"solver": g.solver if g.rover_obs else "events"}
        traj = None
        if g.rover_obs is not None:
            job = GnssJob(
                rover_obs=cfg.resolve(g.rover_obs), output_dir=out, base_obs=cfg.resolve(g.base_obs),
                nav=[cfg.resolve(p) for p in g.nav], products=[cfg.resolve(p) for p in g.products],
                antex=cfg.resolve(g.antex), solution=g.solution,
                options={"config": cfg.resolve(g.config), "extra_args": list(g.extra_args),
                         "sigma_h": g.sigma_h, "sigma_v": g.sigma_v},
            )
            ctx.progress(0.05, f"GNSS: {g.solver}")
            try:
                traj = make_solver(g.solver, g.executable, g.function).solve(job)
            except PipelineError:
                raise
            except Exception as exc:
                raise PipelineError(f"GNSS solver {g.solver!r} failed: {exc}") from exc
            if traj.crs != "EPSG:4979":
                raise PipelineError(f"GNSS solver returned coordinates in {traj.crs}; EPSG:4979 is expected")
            write_trajectory(out / "trajectory.csv", traj)
            q = traj.quality if traj.quality is not None else np.zeros(len(traj))
            metrics.update({"epochs": len(traj), "start": float(traj.times[0]), "end": float(traj.times[-1]),
                            "fixed_fraction": float(np.mean(q == 1)), "meta": traj.meta})
            log.info("GNSS trajectory: %d epochs, %.0f%% fixed", len(traj), 100 * metrics["fixed_fraction"])
        ctx.progress(0.8, "GNSS: camera positions")
        if g.events:
            photos = project_images(cfg, keep_excluded=True)
            names = image_names(cfg, photos)
            folders = {n: p.parent for n, p in zip(names, photos)}
            rows, n_events, unmatched = [], 0, 0
            floor = (g.sigma_h, g.sigma_h, g.sigma_v)
            for ev_path in g.events:
                ev = read_mrk(cfg.resolve(ev_path), g.events_week, g.events_time)
                n_events += len(ev)
                llh, sig, ok = camera_positions(ev, traj, g.max_time_gap_s, g.apply_offsets, floor)
                assigned = assign_images(ev, names, folders)
                for name, i in sorted(assigned.items()):
                    if ok[i]:
                        rows.append((name, llh[i], sig[i]))
                unmatched += len(ev) - len(assigned)
            if not rows:
                raise PipelineError("no image matched an exposure event with a GNSS position")
            write_cameras(out / "camera_positions.csv", rows)
            metrics.update({"events": n_events, "cameras": len(rows), "events_without_image": unmatched})
            result = out / "camera_positions.csv"
        else:
            result = out / "trajectory.csv"
        write_json(out / "metrics.json", metrics)
        ctx.metrics[self.name] = {k: v for k, v in metrics.items() if k != "meta"}
        return {"gnss_positions": result}

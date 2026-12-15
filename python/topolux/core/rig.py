"""Multi-camera rigs: which camera took each photo and which photos belong together.

A rig (such as a five-camera oblique head) holds cameras fixed to each other
that take their photos at the same moment; such a set of photos is a frame.
The photos of each camera sit in their own sub folder. Frames are found by
file name (``nadir/0001.jpg`` and ``left/0001.jpg``) or by capture time.

DJI oblique missions with one camera on a gimbal (Zenmuse P1 Smart Oblique,
Mavic 3 Enterprise oblique capture) take their photos one after another from
different positions, so they are no rig; their presets switch on the
oblique handling only (matching by viewing direction, PatchMatch for the
oblique photos).
"""

from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import PurePosixPath

import numpy as np

log = logging.getLogger(__name__)

AUTO_SHARE = 0.8  # "auto": share of the photos that must fall into frames of two or more cameras
NAME_TIME_SPREAD_S = 1.5  # "auto" frames by name: largest time spread inside a frame (whole-second EXIF times)


def matrix_from_opk(omega: float, phi: float, kappa: float) -> np.ndarray:
    """M = Rx(omega) Ry(phi) Rz(kappa) (degrees): the camera's axes as columns in the reference camera's axes."""
    o, p, k = (math.radians(v) for v in (omega, phi, kappa))
    Rx = np.array([[1, 0, 0], [0, math.cos(o), -math.sin(o)], [0, math.sin(o), math.cos(o)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(k), -math.sin(k), 0], [math.sin(k), math.cos(k), 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


def opk_from_matrix(M: np.ndarray) -> tuple[float, float, float]:
    """Inverse of :func:`matrix_from_opk` (degrees)."""
    phi = math.asin(max(-1.0, min(1.0, float(M[0, 2]))))
    omega = math.atan2(-float(M[1, 2]), float(M[2, 2]))
    kappa = math.atan2(-float(M[0, 1]), float(M[0, 0]))
    return math.degrees(omega), math.degrees(phi), math.degrees(kappa)


def sensor_constants(rotation_deg, offset_m) -> tuple[np.ndarray, np.ndarray]:
    """R_s, t_s of x_sensor = R_s x_ref + t_s from the camera's rotation and centre in the reference axes."""
    M = matrix_from_opk(*rotation_deg)
    c = np.asarray(offset_m if offset_m is not None else (0.0, 0.0, 0.0), float)
    return M.T, -M.T @ c


@dataclass(frozen=True)
class RigPreset:
    name: str
    description: str
    rigid: bool
    reference: str = ""
    # sensor name, omega, phi, kappa (deg): nominal mounting against the reference camera
    sensors: tuple[tuple[str, float, float, float], ...] = ()


def _five(tilt: float) -> tuple[tuple[str, float, float, float], ...]:
    return (("nadir", 0.0, 0.0, 0.0), ("forward", tilt, 0.0, 0.0), ("backward", -tilt, 0.0, 0.0),
            ("left", 0.0, -tilt, 0.0), ("right", 0.0, tilt, 0.0))


PRESETS: dict[str, RigPreset] = {
    "oblique-5x45": RigPreset("oblique-5x45", "five-camera oblique head: nadir camera and four cameras tilted 45 deg "
                              "forward, backward, left and right", True, "nadir", _five(45.0)),
    "oblique-5x30": RigPreset("oblique-5x30", "five-camera oblique head with the side cameras tilted 30 deg",
                              True, "nadir", _five(30.0)),
    "dji-p1-smart-oblique": RigPreset("dji-p1-smart-oblique", "DJI Zenmuse P1 Smart Oblique: one camera turned by "
                                      "the gimbal, photos one after another (no rig; oblique handling only)", False),
    "dji-m3e-oblique": RigPreset("dji-m3e-oblique", "DJI Mavic 3 Enterprise oblique capture: one camera turned by "
                                 "the gimbal (no rig; oblique handling only)", False),
}


@dataclass
class RigPlan:
    """Sensor and frame of each photo; empty when no rig is used."""

    active: bool = False
    reason: str = ""
    sensor_of: dict[str, str] = field(default_factory=dict)  # photo name -> sensor
    frame_of: dict[str, int] = field(default_factory=dict)   # photo name -> frame number
    sensors: list[str] = field(default_factory=list)
    frames: int = 0
    complete_frames: int = 0
    frames_by: str = ""
    preset: str = ""
    oblique: bool = False  # oblique handling asked for (preset), also without a rig

    def summary(self) -> dict:
        return {"active": self.active, "reason": self.reason, "sensors": self.sensors, "frames": self.frames,
                "complete_frames": self.complete_frames, "frames_by": self.frames_by, "preset": self.preset,
                "photos": len(self.sensor_of)}


def folder_of(name: str) -> str:
    """Sub folder of a photo name ("" for photos at the top)."""
    parent = str(PurePosixPath(name.replace("\\", "/")).parent)
    return "" if parent == "." else parent


def _sensor_names(names: list[str], cfg, preset: RigPreset | None = None) -> dict[str, str]:
    """Sensor of each photo: the configured folders, else the sub folder.

    With a preset whose camera names match some of the sub folders, only those
    folders belong to the rig: photos in other folders (a second, higher nadir
    flight, say) stay single photos in the same block.
    """
    out: dict[str, str] = {}
    folders = {}
    for s in cfg.sensors:
        folders[(s.folder or s.name).strip("/\\").replace("\\", "/")] = s.name
    if not folders and preset is not None and preset.sensors:
        known = {name for name, *_ in preset.sensors}
        if any(PurePosixPath(folder_of(n)).name in known for n in names):
            folders = {name: name for name in known}
    for n in names:
        f = folder_of(n)
        if folders:
            hit = [name for fol, name in folders.items() if f == fol or f.endswith("/" + fol)]
            if hit:
                out[n] = hit[0]
        elif f:
            out[n] = f
    return out


def _frames_by_name(sensor_of: dict[str, str]) -> dict[str, int]:
    keys: dict[str, int] = {}
    out = {}
    for n in sorted(sensor_of):
        k = PurePosixPath(n.replace("\\", "/")).stem.lower()
        out[n] = keys.setdefault(k, len(keys))
    return out


def _frames_by_time(sensor_of: dict[str, str], times: dict[str, float], tol: float) -> dict[str, int]:
    items = sorted((t, n) for n, t in times.items() if n in sensor_of and t is not None)
    out: dict[str, int] = {}
    frame, start, seen = -1, -math.inf, set()
    for t, n in items:
        s = sensor_of[n]
        if t - start > tol or s in seen:
            frame += 1
            start, seen = t, set()
        seen.add(s)
        out[n] = frame
    return out


def _frame_stats(frame_of: dict[str, int], sensor_of: dict[str, str]) -> tuple[int, int, int, bool]:
    """Frames, frames with every sensor, photos in frames of two or more, whether a sensor repeats in a frame."""
    members: dict[int, list[str]] = defaultdict(list)
    for n, f in frame_of.items():
        members[f].append(sensor_of[n])
    n_sensors = len(set(sensor_of.values()))
    multi = sum(len(m) for m in members.values() if len(m) >= 2)
    dup = any(len(m) != len(set(m)) for m in members.values())
    complete = sum(1 for m in members.values() if len(set(m)) == n_sensors)
    return len(members), complete, multi, dup


def _time_spread_ok(frame_of: dict[str, int], times: dict[str, float | None]) -> bool:
    by: dict[int, list[float]] = defaultdict(list)
    for n, f in frame_of.items():
        if times.get(n) is not None:
            by[f].append(times[n])
    if not by:
        return False
    spreads = [max(v) - min(v) for v in by.values() if len(v) >= 2]
    return bool(spreads) and float(np.median(spreads)) <= NAME_TIME_SPREAD_S and \
        sum(s <= NAME_TIME_SPREAD_S for s in spreads) >= AUTO_SHARE * len(spreads)


def plan(names: list[str], times: dict[str, float | None], cfg) -> RigPlan:
    """Find the rig cameras and frames of a photo set for the ``[rig]`` section ``cfg``."""
    preset = PRESETS.get(cfg.preset) if cfg.preset else None
    if cfg.preset and preset is None:
        raise ValueError(f"unknown rig preset {cfg.preset!r}; known: {', '.join(PRESETS)}")
    out = RigPlan(preset=cfg.preset, oblique=preset is not None)
    if cfg.mode == "off":
        out.reason = "switched off"
        return out
    if preset is not None and not preset.rigid:
        out.reason = f"{preset.name}: one camera on a gimbal, no rig"
        return out
    sensor_of = _sensor_names(names, cfg, preset)
    sensors = sorted(set(sensor_of.values()))
    explicit = cfg.mode == "on" or preset is not None or bool(cfg.sensors)
    if len(sensors) < 2:
        out.reason = "the photos are not in one sub folder per camera"
        if explicit:
            log.warning("rig: %s; processed without a rig", out.reason)
        return out
    counts = Counter(sensor_of.values())
    if min(counts.values()) < 3 and not explicit:
        out.reason = "a sub folder holds fewer than three photos"
        return out
    ok_name = ok_time = None
    if cfg.frames_by in ("auto", "name"):
        fr = _frames_by_name(sensor_of)
        n_fr, complete, multi, dup = _frame_stats(fr, sensor_of)
        good = not dup and multi >= AUTO_SHARE * len(sensor_of)
        if cfg.frames_by == "name" or (good and (explicit or _time_spread_ok(fr, times))):
            ok_name = (fr, n_fr, complete)
    if ok_name is None and cfg.frames_by in ("auto", "time"):
        tms = {n: times.get(n) for n in sensor_of}
        if sum(t is not None for t in tms.values()) >= AUTO_SHARE * len(sensor_of):
            fr = _frames_by_time(sensor_of, tms, cfg.time_tolerance_s)
            n_fr, complete, multi, dup = _frame_stats(fr, sensor_of)
            if cfg.frames_by == "time" or multi >= AUTO_SHARE * len(sensor_of):
                ok_time = (fr, n_fr, complete)
    chosen, by = (ok_name, "name") if ok_name is not None else (ok_time, "time")
    if chosen is None:
        out.reason = "no frames found: photos of one moment share neither a file name nor a capture time"
        if explicit:
            log.warning("rig: %s; processed without a rig", out.reason)
        return out
    fr, n_fr, complete = chosen
    out.active = True
    out.sensor_of = sensor_of
    out.frame_of = fr
    out.sensors = sensors
    out.frames = n_fr
    out.complete_frames = complete
    out.frames_by = by
    out.reason = f"{len(sensors)} cameras, {n_fr} frames by {by}"
    return out


def nominal(cfg, sensors: list[str], reference: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Sensor constants (R_s, t_s) given in the sensor list or the preset, relative to ``reference``."""
    given: dict[str, tuple[list[float], list[float] | None]] = {}
    preset = PRESETS.get(cfg.preset) if cfg.preset else None
    if preset is not None and preset.rigid:
        for n, o, p, k in preset.sensors:
            given[n] = ([o, p, k], None)
    for s in cfg.sensors:
        if s.rotation_deg is not None:
            given[s.name] = (list(s.rotation_deg), list(s.offset_m) if s.offset_m is not None else None)
    if reference not in given:
        return {}
    Mr = matrix_from_opk(*given[reference][0])
    cr = np.asarray(given[reference][1] or (0, 0, 0), float)
    out = {}
    for n in sensors:
        if n == reference or n not in given:
            continue
        Mn = matrix_from_opk(*given[n][0])
        cn = np.asarray(given[n][1] or (0, 0, 0), float)
        M = Mr.T @ Mn  # sensor axes in the reference camera's axes
        c = Mr.T @ (cn - cr)
        out[n] = (M.T, -M.T @ c)
    return out


__all__ = ["PRESETS", "RigPlan", "RigPreset", "matrix_from_opk", "nominal", "opk_from_matrix", "plan",
           "sensor_constants"]

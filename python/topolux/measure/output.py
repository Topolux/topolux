"""Profile and cross-section files: CSV tables and DXF drawings."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from topolux.measure.geometry import chainage_text


def _num(v: float, nd: int = 3) -> str:
    return "" if not np.isfinite(v) else f"{v:.{nd}f}"


def write_profile_csv(path: str | Path, prof: dict) -> Path:
    """Chainage, x, y and one height column per surface."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(prof["z"])
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["chainage_m", "x", "y", *(f"z_{n.lower()}" for n in names)])
        for i, c in enumerate(prof["chainage"]):
            w.writerow([_num(c), _num(prof["x"][i]), _num(prof["y"][i]), *(_num(prof["z"][n][i]) for n in names)])
    return path


def write_sections_csv(path: str | Path, res: dict) -> Path:
    """One row per sample: station, offset, x, y and the heights."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = res["surfaces"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["station", "station_m", "offset_m", "x", "y", *(f"z_{n.lower()}" for n in names)])
        for s in res["sections"]:
            for i, o in enumerate(s["offset"]):
                w.writerow([s["label"], _num(s["station_m"]), _num(o), _num(s["xs"][i]), _num(s["ys"][i]),
                            *(_num(s["z"][n][i]) for n in names)])
    return path


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Index ranges [a, b) of consecutive True values with at least two samples."""
    out, start = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= 2:
                out.append((start, i))
            start = None
    return out


def write_sections_dxf(path: str | Path, res: dict, sheet: bool = True, exaggeration: float = 1.0) -> Path:
    """Cross-sections as a DXF drawing.

    In map coordinates: the axis (layer AXIS), the section lines with their
    station labels (STATION) and each surface's section as a 3D polyline
    (SECTION_<SURFACE>). With ``sheet`` a second file ``<name>_sheet.dxf``
    draws every section flat (offset across, height up, ``exaggeration``
    times), one under the other, with a datum line and the station label,
    ready to plot.
    """
    from topolux.vector.formats import _ezdxf

    ezdxf = _ezdxf()
    names = res["surfaces"]
    colors = [1, 3, 5, 6, 2]  # red, green, blue, magenta, yellow (ACI)
    doc = ezdxf.new("R2013")
    doc.units = 6
    msp = doc.modelspace()
    doc.layers.add("AXIS", color=7)
    doc.layers.add("STATION", color=8)
    for i, n in enumerate(names):
        doc.layers.add(f"SECTION_{n.upper()}", color=colors[i % len(colors)])
    axis = np.asarray(res["axis"])[:, :2]
    msp.add_lwpolyline(axis.tolist(), format="xy", dxfattribs={"layer": "AXIS"})
    text_h = max(0.2, res["width_m"] / 40)
    for s in res["sections"]:
        xs, ys = s["xs"], s["ys"]
        msp.add_line((xs[0], ys[0]), (xs[-1], ys[-1]), dxfattribs={"layer": "STATION"})
        t = msp.add_text(s["label"], height=text_h, dxfattribs={"layer": "STATION"})
        t.set_placement((xs[-1], ys[-1]))
        for n in names:
            z = s["z"][n]
            for a, b in _runs(np.isfinite(z)):
                msp.add_polyline3d(np.column_stack([xs[a:b], ys[a:b], z[a:b]]).tolist(),
                                   dxfattribs={"layer": f"SECTION_{n.upper()}"})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(path)
    if sheet:
        write_sheet_dxf(path.with_name(path.stem + "_sheet.dxf"), res, exaggeration)
    return path


def write_sheet_dxf(path: str | Path, res: dict, exaggeration: float = 1.0) -> Path:
    """The sections drawn flat, one under the other (see :func:`write_sections_dxf`)."""
    from topolux.vector.formats import _ezdxf

    ezdxf = _ezdxf()
    names = res["surfaces"]
    colors = [1, 3, 5, 6, 2]
    doc = ezdxf.new("R2013")
    doc.units = 6
    msp = doc.modelspace()
    doc.layers.add("FRAME", color=8)
    doc.layers.add("TEXT", color=7)
    for i, n in enumerate(names):
        doc.layers.add(f"SECTION_{n.upper()}", color=colors[i % len(colors)])
    w = res["width_m"]
    text_h = max(0.2, w / 40)
    cursor = 0.0
    for s in res["sections"]:
        zs = np.concatenate([s["z"][n] for n in names]) if names else np.zeros(1)
        zs = zs[np.isfinite(zs)]
        if zs.size == 0:
            continue
        datum = float(np.floor(zs.min()))
        top = float(zs.max())
        h = (top - datum) * exaggeration
        y0 = cursor - h - 2 * text_h
        o = s["offset"]
        msp.add_lwpolyline([(o[0], y0), (o[-1], y0)], format="xy", dxfattribs={"layer": "FRAME"})
        msp.add_line((0.0, y0), (0.0, y0 + h + text_h), dxfattribs={"layer": "FRAME"})
        t = msp.add_text(f"{s['label']}   {datum:.0f} m", height=text_h, dxfattribs={"layer": "TEXT"})
        t.set_placement((o[0], y0 + h + 0.6 * text_h))
        for n in names:
            z = s["z"][n]
            for a, b in _runs(np.isfinite(z)):
                pts = np.column_stack([o[a:b], y0 + (z[a:b] - datum) * exaggeration])
                msp.add_lwpolyline(pts.tolist(), format="xy", dxfattribs={"layer": f"SECTION_{n.upper()}"})
        cursor = y0 - 2 * text_h
    path = Path(path)
    doc.saveas(path)
    return path


__all__ = ["chainage_text", "write_profile_csv", "write_sections_csv", "write_sections_dxf", "write_sheet_dxf"]

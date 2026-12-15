"""Quality report pieces: overlap map, photo counts, residuals, PDF."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing

import numpy as np
import pytest
from topolux import accel
from topolux.core.model import Camera, ImageRecord, Observations, Pose, Reconstruction
from topolux.raster.grid import GridSpec
from topolux.report import quality

F, W, H, ALT = 3000.0, 4000, 3000, 100.0  # footprint 133.3 m across (image x, east) and 100 m along (image y)
FORWARD, SIDE = 0.75, 0.65


def nadir_flight(lines: int = 8, per_line: int = 14) -> Reconstruction:
    """Flight lines along north with the given forward and side overlap over flat ground at z = 0."""
    along = H / F * ALT * (1 - FORWARD)   # 25 m between photos
    across = W / F * ALT * (1 - SIDE)     # 46.7 m between lines
    R = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])  # image x east, image y south, looking down
    recon = Reconstruction(cameras={1: Camera(1, "OPENCV", W, H, [F, F, W / 2, H / 2, 0, 0, 0, 0], "plan")})
    k = 0
    for i in range(lines):
        for j in range(per_line):
            k += 1
            C = np.array([i * across, j * along, ALT])
            recon.images[k] = ImageRecord(k, f"P{k:03d}.JPG", "", 1, W, H)
            recon.poses[k] = Pose(R, -R @ C)
    return recon, (lines - 1) * across, (per_line - 1) * along


@pytest.mark.parametrize("native", [True, False])
def test_overlap_matches_flight_plan(native):
    if native and not accel.native_available():
        pytest.skip("compiled core not built")
    recon, xmax, ymax = nadir_flight()
    spec = GridSpec.from_bounds(-81.3, -61.3, xmax + 80, ymax + 60, 2.0)  # cell centres off the footprint edges
    dsm = np.zeros((spec.nrows, spec.ncols), np.float32)
    old = accel.using_native()
    accel.set_native(native)
    try:
        count, out = quality.overlap_counts(recon, dsm, spec, cell=4.0)
    finally:
        accel.set_native(old)
    assert out.res == 4.0 and count.dtype == np.int16
    xs = out.x_left + (np.arange(out.ncols) + 0.5) * out.res
    ys = out.y_top - (np.arange(out.nrows) + 0.5) * out.res
    inner = count[np.ix_((ys > 100) & (ys < ymax - 100), (xs > 120) & (xs < xmax - 120))]
    expected = 1 / ((1 - FORWARD) * (1 - SIDE))  # 11.4 photos over a spot in the middle of the block
    assert inner.mean() == pytest.approx(expected, rel=0.05)
    assert np.median(inner) == 12  # three lines by four photos; cells on a footprint edge may see one more line
    assert inner.min() >= 8 and inner.max() <= 15
    stats = quality.overlap_stats(count)
    assert stats["good_fraction"] > 0.6 and stats["none_fraction"] > 0  # the margin outside the block is empty
    rgba = quality.count_rgba(count)
    assert tuple(rgba[count.shape[0] // 2, count.shape[1] // 2]) == quality.GOOD_COLOUR


def test_overlap_marks_missing_surface():
    recon, xmax, ymax = nadir_flight(2, 3)
    spec = GridSpec.from_bounds(0, 0, xmax, ymax, 2.0)
    dsm = np.zeros((spec.nrows, spec.ncols), np.float32)
    dsm[:5] = np.nan
    count, out = quality.overlap_counts(recon, dsm, spec)
    assert out is spec and (count[:5] == -1).all() and (count[5:] >= 0).all()


def test_overlap_cell_is_never_finer_than_dsm():
    spec = GridSpec.from_bounds(0, 0, 1000, 500, 0.05)
    assert quality.overlap_cell(spec) == pytest.approx(5.0)  # about 200 cells across the longer side
    assert quality.overlap_cell(spec, 0.01) == 0.05
    assert quality.overlap_cell(spec, 2.0) == 2.0


def _database(path, names, keypoints, pairs):
    with closing(sqlite3.connect(path)) as con:
        con.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
        con.execute("CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        con.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, "
                    "data BLOB, config INTEGER)")
        for i, n in enumerate(names, 1):
            con.execute("INSERT INTO images VALUES (?, ?, 1)", (i, n))
            con.execute("INSERT INTO keypoints VALUES (?, ?, 6, NULL)", (i, keypoints[i - 1]))
        for (a, b), n in pairs.items():
            con.execute("INSERT INTO two_view_geometries VALUES (?, ?, 2, NULL, 2)",
                        (a * 2147483647 + b, n))
        con.commit()


def test_photo_counts_from_colmap_database(tmp_path):
    db = tmp_path / "database.db"
    _database(db, ["a.jpg", "b.jpg", "c.jpg"], [900, 800, 700], {(1, 2): 120, (1, 3): 40, (2, 3): 0})
    m = quality.colmap_matches(db)
    assert m["a.jpg"] == {"keypoints": 900, "matches": 160, "matched_photos": 2}
    assert m["b.jpg"] == {"keypoints": 800, "matches": 120, "matched_photos": 1}
    assert m["c.jpg"]["matched_photos"] == 1
    assert quality.colmap_matches(tmp_path / "missing.db") == {}

    recon = Reconstruction(cameras={1: Camera(1, "OPENCV", 100, 80, [90, 90, 50, 40, 0, 0, 0, 0])})
    for i, n in enumerate(["a.jpg", "b.jpg", "c.jpg"], 1):
        recon.images[i] = ImageRecord(i, n, "", 1, 100, 80)
        recon.observations[i] = Observations(np.zeros((5, 2)), np.array([1, 2, -1, 3, -1]) if i < 3 else
                                             np.array([-1, -1, -1, -1, 4]))
    recon.poses[1] = recon.poses[2] = Pose(np.eye(3), np.zeros(3))
    rows = quality.photo_stats(recon, db)
    assert [r["name"] for r in rows] == ["a.jpg", "b.jpg", "c.jpg"]
    assert rows[0]["tie_points"] == 3 and rows[0]["matches"] == 160 and rows[2]["registered"] is False
    s = quality.photo_summary(rows)
    assert s["keypoints_median"] == 800 and s["tie_points_median"] == 3 and s["matches_median"] == 140
    # without a database the keypoints are the observations of the model
    assert quality.photo_stats(recon)[0]["keypoints"] == 5


def test_residual_grid_and_histogram():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, [800, 600], (5000, 2))
    d = np.c_[(xy[:, 0] - 400) / 400, np.zeros(len(xy))]  # radial-like pattern along x
    g = quality.residual_grid(xy, d, 800, 600, cols=8, rows=6)
    assert g["cols"] == 8 and len(g["mean"]) == 6 and sum(map(sum, g["counts"])) == 5000
    assert g["mean"][0][0][0] < -0.7 and g["mean"][0][7][0] > 0.7
    sparse = quality.residual_grid(xy[:10], d[:10], 800, 600)
    assert any(v is None for row in sparse["mean"] for v in row)
    h = quality.histogram(np.abs(rng.normal(0, 0.5, 1000)), bins=10)
    assert len(h["edges"]) == 11 and sum(h["counts"]) + h["above"] == 1000
    assert quality.histogram(np.array([np.nan])) == {}


def test_pdf_from_report_data(tmp_path):
    pytest.importorskip("reportlab")
    from topolux.report import charts
    from topolux.report.pdf import write_pdf

    hist = quality.histogram(np.abs(np.random.default_rng(1).normal(0, 0.4, 500)))
    data = {
        "project": "Çalışma alanı", "version": "1.13.0", "created": "2026-12-15",
        "summary": [("Photos", "10 / 10"), ("Reprojection error", "0.41 px")],
        "warnings": ["Odak uzaklığı ile k1 arasında yüksek korelasyon"],
        "figures": {"histogram": charts.histogram(hist)},
        "residuals": {"histogram": hist, "cameras": []},
        "timings": {"sfm": 12.0, "dense": 30.0},
    }
    out = write_pdf(data, tmp_path / "report.pdf")
    raw = out.read_bytes()
    assert raw.startswith(b"%PDF") and b"%%EOF" in raw[-64:]
    assert len(re.findall(rb"/Type\s*/Page\b", raw)) >= 1
    assert not (tmp_path / "report.pdf.part").exists()

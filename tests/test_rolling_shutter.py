"""Rolling shutter: camera table, motion model, bundle adjustment and orthophoto kernels."""

import numpy as np
import pytest
from topolux.ba import BundleOptions, BundleProblem, solve
from topolux.core import rolling_shutter as rs
from topolux.core.model import Pose

BROWN = np.array([2000.0, 2000.0, 1000.0, 750.0, -0.05, 0.01, 0.001, -0.0005, 0, 0, 0, 0])
NADIR = np.diag([1.0, -1.0, -1.0])


def test_camera_table():
    assert rs.lookup("DJI", "FC330").readout_ms == 33.0
    assert rs.lookup("DJI", "l2d-20c").readout_ms == 16.0
    assert rs.lookup("", "DJI FC550").readout_ms == 47.0  # camera labels "make model"
    assert rs.lookup("DJI", "FC6310").rolling is False
    assert rs.lookup("Acme", "X1") is None
    for s in rs.KNOWN.values():
        assert s.source and (s.readout_ms is None or 5 < s.readout_ms < 100)
    r = rs.resolve("DJI", "FC330")
    assert r.ms == pytest.approx(33.0) and "Phantom 4" in r.reason
    assert rs.resolve("DJI", "FC330", False).seconds == 0
    assert rs.resolve("DJI", "FC6310").seconds == 0  # mechanical shutter
    assert rs.resolve("DJI", "FC3411").seconds == 0  # rolling, readout not measured
    unknown = rs.resolve("Acme", "X1")
    assert unknown.seconds == 0 and "readout_ms" in unknown.reason
    assert rs.resolve("Acme", "X1", "auto", 25.0).ms == pytest.approx(25.0)  # the project setting wins
    assert rs.resolve("DJI", "FC330", True, 0.0).seconds == 0


def test_projection_matches_row_camera():
    """A point projected with the motion lands on the row whose linear camera sees it there."""
    rng = np.random.default_rng(0)
    C = np.array([10.0, 5.0, 100.0])
    R, t = NADIR, -NADIR @ C
    motion = np.r_[0.03, -0.02, 0.05, NADIR @ np.array([12.0, 3.0, -0.5])]
    P = np.c_[rng.uniform(-20, 40, 50), rng.uniform(-20, 30, 50), rng.normal(0, 3, 50)]
    u, v, _ = rs.project(P, BROWN, R, t, motion, 0.03, 1500, iterations=10)
    from topolux.core.camera import project

    for k in range(len(P)):
        Rk, tk = rs.view_at(R, t, motion, rs.row_time(v[k], 1500, 0.03))
        uv, _ = project(P[k:k + 1], Rk, tk, BROWN)
        np.testing.assert_allclose(uv[0], [u[k], v[k]], atol=1e-6)
    shift = rs.shift_px(P, BROWN, R, t, motion, 0.03, 1500)
    assert 1.0 < np.median(shift) < 10.0
    u0, v0, _ = rs.project(P, BROWN, R, t)
    np.testing.assert_allclose(rs.project(P, BROWN, R, t, motion, 0.0, 1500)[0], u0)  # no readout, no motion


def test_pose_keeps_motion(tmp_path):
    from topolux.core.model import Reconstruction

    p = Pose(NADIR, np.array([1.0, 2.0, 3.0]), motion=np.arange(6.0), readout=0.033)
    q = Pose.from_dict(p.to_dict())
    assert q.rolling and q.readout == 0.033
    np.testing.assert_array_equal(q.motion, np.arange(6.0))
    plain = Pose.from_dict(Pose(NADIR, np.zeros(3)).to_dict())
    assert not plain.rolling and plain.motion is None
    recon = Reconstruction(poses={1: p})
    moved = recon.transform(2.0, np.eye(3), np.zeros(3), recon.frame).poses[1]
    np.testing.assert_allclose(moved.motion, [0, 1, 2, 6, 8, 10])  # velocity scales with the frame, rotation not


def _motion_problem(readout=0.03):
    rng = np.random.default_rng(3)
    R, t, C, M = [], [], [], []
    for j in range(3):
        d = 1 if j % 2 == 0 else -1
        for i in range(6):
            c = np.array([i * 20.0, j * 30.0, 100.0])
            r = NADIR if d > 0 else np.diag([-1.0, 1.0, -1.0])
            R.append(r)
            t.append(-r @ c)
            C.append(c)
            M.append(np.r_[rng.normal(0, 0.02, 3), r @ np.array([d * 10.0, 0, 0])])
    R, t, C, M = map(np.array, (R, t, C, M))
    X = np.c_[rng.uniform(-30, 130, 600), rng.uniform(-30, 90, 600), rng.normal(0, 4, 600)]
    op, pt, uv = [], [], []
    for i in range(len(R)):
        u, v, z = rs.project(X, BROWN, R[i], t[i], M[i], readout, 1500, iterations=8)
        ok = (u > 0) & (u < 2000) & (v > 0) & (v < 1500)
        op += [i] * int(ok.sum())
        pt += list(np.flatnonzero(ok))
        uv += list(np.c_[u, v][ok])
    op, pt, uv = np.array(op), np.array(pt), np.array(uv)
    seen = np.bincount(pt, minlength=len(X)) >= 3  # points seen once are free along their ray
    keep = seen[pt]
    X = X[seen]
    op, pt, uv = op[keep], (np.cumsum(seen) - 1)[pt[keep]], uv[keep]
    uv = uv + rng.normal(0, 0.3, (len(uv), 2))
    N = len(R)
    p = BundleProblem(R.copy(), t + rng.normal(0, 0.2, t.shape), BROWN[None].copy(), np.zeros(N),
                      X + rng.normal(0, 0.2, X.shape), op, pt, uv, 1.0,
                      intr_free=np.r_[1, 1, np.zeros(7)][None], center_prior=C,
                      center_sigma=np.full(C.shape, 0.02), obs_time=rs.row_time(uv[:, 1], 1500, readout),
                      motion=M * [0, 0, 0, 1, 1, 1], motion_free=np.ones((N, 6)), motion_prior=M * [0, 0, 0, 1, 1, 1],
                      motion_sigma=np.tile([0.03, 0.03, 0.03, 1.0, 1.0, 1.0], (N, 1)))
    return p, X, M


def test_bundle_with_motion_native_matches_numpy():
    from topolux import accel

    if not accel.native_available():
        pytest.skip("native core not built")
    p, X, M = _motion_problem()
    a = solve(p.copy(), BundleOptions(huber=0), native=True)
    b = solve(p.copy(), BundleOptions(huber=0), native=False)
    np.testing.assert_allclose(a.problem.motion, b.problem.motion, atol=1e-4)
    np.testing.assert_allclose(a.problem.X, b.problem.X, atol=1e-4)
    assert np.sqrt(np.mean(a.errors ** 2)) < 0.45
    assert np.abs(a.problem.motion[:, 3:] - M[:, 3:]).max() < 1.5  # velocity stays near the measured one
    # the solve without the motion leaves a larger error in the image
    q = p.copy()
    q.obs_time[:] = 0
    q.motion_free[:] = 0
    c = solve(q, BundleOptions(huber=0), native=True)
    assert np.sqrt(np.mean(c.errors ** 2)) > 1.3 * np.sqrt(np.mean(a.errors ** 2))


# -- adjustment of a survey ----------------------------------------------------

pyproj = pytest.importorskip("pyproj")
SETTINGS = dict(refine_intrinsics=("f", "pp", "k1", "k2"), use_positions=True)


@pytest.mark.parametrize("speed_in_photo", [False, True])
def test_correction_improves_check_points(speed_in_photo):
    from synthetic import rolling_shutter_block
    from topolux.ba import AdjustSettings, adjust

    recon, control, _ = rolling_shutter_block(speed_in_photo=speed_in_photo)
    off = adjust(recon, control, AdjustSettings(**SETTINGS, rolling_shutter=False)).report
    on = adjust(recon, control, AdjustSettings(**SETTINGS)).report
    assert not off["rolling_shutter"]["enabled"]
    shutter = on["rolling_shutter"]
    assert shutter["enabled"] and shutter["images"] == len(recon.poses)
    assert shutter["speed_from"] == {"photo" if speed_in_photo else "positions": len(recon.poses)}
    assert shutter["cameras"][0]["readout_ms"] == pytest.approx(33.0)
    assert 2.0 < shutter["effect"]["median_px"] < 8.0
    assert on["cp_stats"]["rmse_xyz"] < 0.5 * off["cp_stats"]["rmse_xyz"]
    assert on["cp_stats"]["rmse_xyz"] < 0.025
    # the uncorrected solve bends the calibration (the aspect ratio takes up the motion), the corrected one not
    fy = [abs(r["intrinsics"][0]["after"]["fy"] - 2000.0) for r in (off, on)]
    assert fy[1] < 2.0 < fy[0]


def test_static_block_unchanged():
    """Photos taken while hovering: the correction is switched on but finds no motion."""
    from synthetic import rolling_shutter_block
    from topolux.ba import AdjustSettings, adjust

    recon, control, _ = rolling_shutter_block(hover=True)
    off = adjust(recon, control, AdjustSettings(**SETTINGS, rolling_shutter=False))
    on = adjust(recon, control, AdjustSettings(**SETTINGS))
    assert on.report["rolling_shutter"]["enabled"]
    assert on.report["rolling_shutter"]["effect"]["max_px"] < 1.0
    assert abs(on.report["cp_stats"]["rmse_xyz"] - off.report["cp_stats"]["rmse_xyz"]) < 0.005
    assert on.report["rolling_shutter"]["speed_m_s"] == pytest.approx(0.0, abs=1e-9)


def test_unknown_camera_not_corrected():
    from synthetic import rolling_shutter_block
    from topolux.ba import AdjustSettings, adjust

    recon, control, _ = rolling_shutter_block(model="Acme X1")
    res = adjust(recon, control, AdjustSettings(**SETTINGS))
    rep = res.report["rolling_shutter"]
    assert not rep["enabled"] and "readout_ms" in rep["cameras"][0]["reason"]
    assert all(not p.rolling for p in res.recon.poses.values())
    res = adjust(recon, control, AdjustSettings(**SETTINGS, readout_ms=33.0))
    assert res.report["rolling_shutter"]["enabled"] and res.report["cp_stats"]["rmse_xyz"] < 0.025
    pose = next(iter(res.recon.poses.values()))
    assert pose.rolling and pose.readout == pytest.approx(0.033)


# -- orthophoto kernels ---------------------------------------------------------


@pytest.mark.parametrize("kernel", ["ortho_accumulate", "ortho_update"])
def test_ortho_kernels_with_motion(kernel):
    from topolux import accel
    from topolux.accel import _numpy

    if not accel.native_available():
        pytest.skip("native core not built")
    from topolux import _core

    rng = np.random.default_rng(0)
    C = np.array([50.0, 50.0, 100.0])
    motion = np.array([0.02, -0.01, 0.03, 10.0, 0.5, 0.2])
    dsm = (rng.random((100, 100)) * 3).astype(np.float32)
    img = (rng.random((150, 200, 3)) * 255).astype(np.uint8)
    brown = BROWN * [0.1, 0.1, 0.1, 0.1, 1, 1, 1, 1, 1, 1, 1, 1]
    outs = []
    for mod in (_numpy, _core):
        best = np.full(dsm.shape, np.inf, np.float32)
        if kernel == "ortho_accumulate":
            ws, acc = np.zeros(dsm.shape, np.float32), np.zeros(dsm.shape + (3,), np.float32)
            n = mod.ortho_accumulate(dsm, 0.0, 100.0, 1.0, brown, NADIR, -NADIR @ C, img, best, ws, acc,
                                     0.02, 0.05, True, 1.0, 1.0, motion, 0.03)
        else:
            acc = np.zeros(dsm.shape + (3,), np.uint8)
            n = mod.ortho_update(dsm, 0.0, 100.0, 1.0, brown, NADIR, -NADIR @ C, img, best, acc, 0.05, motion, 0.03)
        outs.append((n, acc.astype(float)))
    assert outs[0][0] == outs[1][0] > 0
    np.testing.assert_allclose(outs[0][1], outs[1][1], atol=0.51)


def test_orthophoto_follows_the_motion():
    """A cell's colour comes from the row where the moving camera saw it."""
    from topolux import accel

    C = np.array([0.0, 0.0, 100.0])
    brown = np.array([200.0, 200.0, 100.0, 75.0, 0, 0, 0, 0, 0, 0, 0, 0])
    motion = np.array([0.0, 0.0, 0.0, 20.0, 0.0, 0.0])  # 20 m/s along the image x axis
    img = np.zeros((150, 200, 1), np.uint8)
    img[:, :, 0] = np.arange(200)[None, :]  # the colour gives the column
    dsm = np.zeros((1, 1), np.float32)
    out = []
    for m, r in ((None, 0.0), (motion, 0.1)):
        best, ws, acc = np.full((1, 1), np.inf, np.float32), np.zeros((1, 1), np.float32), np.zeros((1, 1, 1),
                                                                                                    np.float32)
        accel.ortho_accumulate(dsm, 20.0, -35.0, 1.0, brown, NADIR, -NADIR @ C, img, best, ws, acc, blend=0.0,
                               visibility=False, motion=m, readout=r)
        out.append(float(acc[0, 0, 0]))
        u, v, _ = rs.project(np.array([[20.5, -35.5, 0.0]]), brown, NADIR, -NADIR @ C, m, r, 150)
        assert out[-1] == pytest.approx(u[0] - 0.5, abs=0.01)
    assert abs(out[1] - out[0]) > 1.0


RS_REPORT = {"cameras": [{"camera": 1, "label": "DJI FC330", "readout_ms": 33.0,
                          "reason": "known rolling shutter camera", "source": "table"}],
             "enabled": True, "images": 32, "speed_m_s": 10.2, "speed_from": {"photo": 30, "positions": 2},
             "speed_fitted_m_s": 10.4, "rotation_deg_s": 1.3, "effect": {"median_px": 3.4, "max_px": 6.1}}


def test_report_shows_the_correction(tmp_path):
    from topolux.report.build import render_html

    data = {"project": "p", "version": "1", "created": "now", "metrics": {}, "warnings": [], "cameras": [],
            "system": {}, "outputs": {}, "timings": {}, "local_frame": {}, "precision": {}, "figures": {},
            "rasters": {}, "georef": {"adjusted": True, "rolling_shutter": RS_REPORT}}
    html = render_html(data)
    assert "Rolling shutter" in html and "32 photos corrected" in html and "3.40 px" in html
    pytest.importorskip("reportlab")
    from topolux.report.pdf import shutter_summary, write_pdf

    text = shutter_summary(RS_REPORT)
    assert "the photo metadata: 30" in text and "6.10 px" in text
    out = write_pdf({"project": "p", "version": "1", "created": "now", "georef": {"adjusted": True,
                     "rolling_shutter": RS_REPORT}, "figures": {}}, tmp_path / "r.pdf")
    assert out.read_bytes().startswith(b"%PDF")


def test_cli_lists_the_table(capsys):
    from topolux.cli import main

    assert main(["shutter", "FC330"]) == 0
    assert "33 ms" in capsys.readouterr().out
    assert main(["shutter", "Acme X1"]) == 1

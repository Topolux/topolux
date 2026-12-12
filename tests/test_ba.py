"""Bundle adjustment: solver correctness, native/NumPy agreement and the adjust stage."""

import json

import numpy as np
import pytest
from topolux import accel
from topolux.ba import BundleOptions, BundleProblem, intrinsic_mask, solve
from topolux.ba._numpy import _project, _rodrigues

TRUE_INTR = np.array([1000.0, 1000.0, 500.0, 375.0, -0.05, 0.01, 0.001, -0.0005, 0.0, 0, 0, 0])


def block_scene(nx=5, ny=4, n_points=400, seed=0, noise_px=0.3):
    """Nadir block over gently rolling ground, with exact camera positions."""
    rng = np.random.default_rng(seed)
    R, t, C = [], [], []
    for i in range(nx):
        for j in range(ny):
            c = np.array([i * 30.0, j * 30.0, 100.0])
            r = np.diag([1.0, -1.0, -1.0]) @ _rodrigues(rng.normal(0, 0.03, (1, 3)))[0]
            R.append(r)
            t.append(-r @ c)
            C.append(c)
    R, t, C = np.array(R), np.array(t), np.array(C)
    X = np.c_[rng.uniform(-20, 140, n_points), rng.uniform(-20, 110, n_points), rng.normal(0, 5, n_points)]
    op, pt, uv = [], [], []
    for i in range(len(R)):
        n = len(X)
        u, ok = _project(np.repeat(R[i:i + 1], n, 0), np.repeat(t[i:i + 1], n, 0), np.repeat(TRUE_INTR[None, :9], n, 0),
                         np.repeat(TRUE_INTR[None, 9:], n, 0), X, np.zeros((n, 3)), np.zeros((n, 3)))
        ok &= (u[:, 0] > 0) & (u[:, 0] < 1000) & (u[:, 1] > 0) & (u[:, 1] < 750)
        for j in np.flatnonzero(ok):
            op.append(i)
            pt.append(j)
            uv.append(u[j])
    uv = np.array(uv) + rng.normal(0, noise_px, (len(uv), 2))
    return BundleProblem(R, t, TRUE_INTR[None], np.zeros(len(R)), X, op, pt, uv, 1.0,
                         intr_free=np.ones((1, 9)), center_prior=C, center_sigma=np.full(C.shape, 0.02))


def perturbed(truth, seed=1):
    rng = np.random.default_rng(seed)
    p = truth.copy()
    p.R[:] = _rodrigues(rng.normal(0, 0.01, (len(p.R), 3))) @ p.R
    p.t[:] += rng.normal(0, 0.5, p.t.shape)
    p.X[:] += rng.normal(0, 0.5, p.X.shape)
    p.intr[0, :4] += [15, -10, 5, 5]
    p.intr[0, 4:9] = 0
    return p


@pytest.fixture(scope="module")
def truth():
    return block_scene()


def test_recovers_block(truth):
    res = solve(perturbed(truth), BundleOptions())
    p = res.problem
    assert res.summary["final_cost"] < 0.01 * res.summary["initial_cost"]
    assert np.abs(p.centers() - truth.centers()).max() < 0.02
    assert abs(p.intr[0, 0] / TRUE_INTR[0] - 1) < 0.005
    assert np.sqrt(np.nanmean(res.errors**2)) < 0.5  # noise is 0.3 px per axis


@pytest.mark.skipif(not accel.native_available(), reason="compiled core not built")
def test_native_matches_numpy(truth):
    start = perturbed(truth, seed=3)
    a = solve(start, BundleOptions(), native=True)
    b = solve(start, BundleOptions(), native=False)
    assert a.summary["backend"] == "native" and b.summary["backend"] == "numpy"
    assert a.summary["final_cost"] == pytest.approx(b.summary["final_cost"], rel=1e-6)
    np.testing.assert_allclose(a.problem.centers(), b.problem.centers(), atol=1e-6)
    np.testing.assert_allclose(a.problem.intr, b.problem.intr, rtol=1e-6, atol=1e-9)


@pytest.mark.skipif(not accel.native_available(), reason="compiled core not built")
def test_iterative_solver_matches_dense(truth):
    start = perturbed(truth, seed=4)
    dense = solve(start, BundleOptions(), native=True)
    pcg = solve(start, BundleOptions(dense_max_dim=0), native=True)
    assert dense.summary["solver"] == "dense_schur" and pcg.summary["solver"] == "iterative_schur"
    assert pcg.summary["final_cost"] == pytest.approx(dense.summary["final_cost"], rel=1e-5)
    np.testing.assert_allclose(pcg.problem.centers(), dense.problem.centers(), atol=1e-4)


def test_fixed_parameters_stay(truth):
    p = perturbed(truth, seed=5)
    p.pose_free[:] = 0
    p.intr_free[:] = 0
    res = solve(p, BundleOptions())
    np.testing.assert_array_equal(res.problem.R, p.R)
    np.testing.assert_array_equal(res.problem.t, p.t)
    np.testing.assert_array_equal(res.problem.intr, p.intr)
    assert not np.array_equal(res.problem.X, p.X)


def test_point_prior_pulls_point(truth):
    p = truth.copy()
    p.point_prior = p.X.copy()
    p.point_sigma = np.full(p.X.shape, np.nan)
    p.point_prior[0] += [0.3, 0.0, 0.0]
    p.point_sigma[0] = 1e-4
    res = solve(p, BundleOptions(), native=False)
    assert res.problem.X[0, 0] == pytest.approx(p.point_prior[0, 0], abs=1e-3)


def test_robust_loss_ignores_blunders(truth):
    p = truth.copy()
    p.obs_uv[::50] += 40.0  # 2 % gross errors
    res = solve(p, BundleOptions(huber=2.0))
    assert np.abs(res.problem.centers() - truth.centers()).max() < 0.05


def test_intrinsic_mask():
    assert intrinsic_mask(["f", "pp"]).tolist() == [1, 1, 1, 1, 0, 0, 0, 0, 0]
    assert intrinsic_mask(["all"]).sum() == 9
    assert intrinsic_mask(["none"]).sum() == 0
    with pytest.raises(ValueError):
        intrinsic_mask(["k7"])


# -- pipeline -----------------------------------------------------------------

pyproj = pytest.importorskip("pyproj")


@pytest.fixture(scope="module")
def perturbed_survey(tmp_path_factory):
    import topolux
    from synthetic import CRS, FakeSfm, make_scene
    from topolux.core.registry import SFM_BACKENDS

    root = tmp_path_factory.mktemp("survey_ba")
    scene = make_scene(root)

    class NoisySfm(FakeSfm):
        perturb = True

    NoisySfm.scene = scene
    SFM_BACKENDS.register("fake_noisy")(NoisySfm)
    (root / "topolux.toml").write_text(f"""
[project]
images = "images"
workdir = "out"
[crs]
target = "{CRS}"
[positions]
source = "file"
file = "positions.csv"
[control]
file = "gcp.csv"
observations = "gcp_obs.csv"
[sfm]
backend = "fake_noisy"
[adjust]
refine_intrinsics = ["f", "pp", "k1", "k2"]
[compute]
threads = 2
""")
    ctx = topolux.Project(root).run(until="adjust")
    return ctx


def test_adjust_stage_improves_accuracy(perturbed_survey):
    ctx = perturbed_survey
    before = json.loads(ctx.artifacts["accuracy"].read_text())
    after = json.loads(ctx.artifacts["accuracy_final"].read_text())
    assert after["adjusted"] and after["georef"]["method"] == "both"
    assert after["cp_stats"]["n"] == 2
    assert after["cp_stats"]["rmse_xyz"] < 0.5 * before["cp_stats"]["rmse_xyz"]
    assert after["cp_stats"]["rmse_xyz"] < 0.03
    assert after["camera_positions"]["rmse_xyz"] < 0.05
    assert after["reprojection_px"]["rms"] < 0.6
    cam = after["intrinsics"][0]
    assert cam["after"]["fx"] == pytest.approx(260.0, rel=0.003)
    assert cam["model"] == "OPENCV"


def test_positions_auto(perturbed_survey):
    import dataclasses

    from topolux.ba.adjust import positions_auto
    from topolux.core.model import ControlSet, Reconstruction

    ctx = perturbed_survey
    recon = Reconstruction.load(ctx.artifacts["georef"])
    control = ControlSet.load(ctx.artifacts["control"])
    n_gcp = sum(p.role == "gcp" for p in control.points.values())
    assert n_gcp >= 3
    used, why = positions_auto(recon, control)
    assert used and "RTK" in why  # the survey's positions are RTK grade
    for im in recon.images.values():  # consumer GNSS
        im.prior = dataclasses.replace(im.prior, sigma=(2.0, 2.0, 3.0))
    used, why = positions_auto(recon, control)
    assert not used and "GCPs" in why
    assert positions_auto(recon, None)[0]
    # the report still compares the adjusted cameras with the left-out positions
    from topolux.ba import AdjustSettings, adjust

    res = adjust(recon, control, AdjustSettings(refine_intrinsics=("f", "pp", "k1", "k2")))
    assert res.report["positions"]["used"] is False
    assert res.report["camera_positions"]["n"] == len(recon.poses)
    assert res.report["cp_stats"]["rmse_xyz"] < 0.03

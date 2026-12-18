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
    X = np.c_[rng.uniform(-20, 30 * nx - 10, n_points), rng.uniform(-20, 30 * ny - 10, n_points),
              rng.normal(0, 5, n_points)]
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


# -- lever arm and timing offset ---------------------------------------------

LEVER = np.array([0.12, -0.25, 0.18])


def test_lever_arm_prior(truth):
    p = truth.copy()
    p.center_prior = truth.antennas() + np.einsum("nji,j->ni", truth.R, LEVER)
    p.lever_arm = LEVER
    start = perturbed(p, seed=6)
    start.lever_arm = p.lever_arm
    res = solve(start, BundleOptions(), native=False)
    assert np.abs(res.problem.centers() - truth.centers()).max() < 0.02
    np.testing.assert_allclose(res.problem.antennas(), p.center_prior, atol=0.02)
    if accel.native_available():
        nat = solve(start, BundleOptions(), native=True)
        assert nat.summary["final_cost"] == pytest.approx(res.summary["final_cost"], rel=1e-6)
        np.testing.assert_allclose(nat.problem.centers(), res.problem.centers(), atol=1e-6)


def test_prior_velocities():
    from topolux.ba.offsets import prior_velocities

    t = np.array([0.0, 2.0, 4.0, 20.0, 22.0, np.nan])
    xyz = np.array([[0, 0, 0], [14, 0, 0], [28, 0, 0], [28, 30, 0], [14, 30, 0], [0, 0, 0]], float)
    v = prior_velocities(t, xyz)
    np.testing.assert_allclose(v[:5, 0], [7, 7, 7, -7, -7])
    assert np.isnan(v[5]).all()


def _survey_with(ctx, lever=None, dt=None):
    """The survey's model with positions moved by a lever arm and a timing error.

    The nine photos are flown as three lines of three, back and forth along x
    at 7 m/s.
    """
    import dataclasses

    from synthetic import CRS, look_down
    from topolux.core.model import ControlSet, Reconstruction
    from topolux.georef import crs as crsmod

    recon = Reconstruction.load(ctx.artifacts["georef"])
    control = ControlSet.load(ctx.artifacts["control"])
    ids = sorted(recon.images, key=lambda i: recon.images[i].name)
    llh = np.array([(recon.images[i].prior.lat, recon.images[i].prior.lon, recon.images[i].prior.h) for i in ids])
    C = crsmod.transform(llh, "EPSG:4979", CRS)  # exact camera centres
    for n, i in enumerate(ids):
        line, step = divmod(n, 3)
        forward = line % 2 == 0
        recon.images[i].timestamp = 1000.0 + 20.0 * line + 2.0 * (step if forward else 2 - step)
        if lever is not None:
            C[n] += look_down(0.05 * (n + 1)).T @ lever
        if dt is not None:
            C[n] -= np.array([7.0 if forward else -7.0, 0.0, 0.0]) * dt
    llh2 = crsmod.transform(C, CRS, "EPSG:4979")
    for n, i in enumerate(ids):
        recon.images[i].prior = dataclasses.replace(recon.images[i].prior, lat=float(llh2[n, 0]),
                                                    lon=float(llh2[n, 1]), h=float(llh2[n, 2]))
    return recon, control


SETTINGS = dict(refine_intrinsics=("f", "pp", "k1", "k2"), use_positions=True)


def test_lever_arm_in_adjustment(perturbed_survey):
    from topolux.ba import AdjustSettings, adjust

    recon, control = _survey_with(perturbed_survey, lever=LEVER)
    off = adjust(recon, control, AdjustSettings(**SETTINGS))
    on = adjust(recon, control, AdjustSettings(**SETTINGS, lever_arm=tuple(LEVER)))
    assert on.report["positions"]["lever_arm"] == pytest.approx(list(LEVER))
    assert on.report["camera_positions"]["rmse_xyz"] < 0.03
    assert on.report["cp_stats"]["rmse_xyz"] < 0.03
    # left out, the offset bends the camera calibration instead
    fx = [abs(r.report["intrinsics"][0]["after"]["fx"] - 260.0) for r in (off, on)]
    assert fx[1] < 0.003 * 260.0 and fx[0] > 3 * fx[1]


def test_time_offset_estimated(perturbed_survey):
    from topolux.ba import AdjustSettings, adjust

    recon, control = _survey_with(perturbed_survey, lever=LEVER, dt=0.08)
    res = adjust(recon, control, AdjustSettings(**SETTINGS, lever_arm=tuple(LEVER), estimate_time_offset=True,
                                                time_offset_s=0.5))
    off = res.report["offsets"]
    assert off["time_offset_estimated"], off
    assert off["time_offset_s"] == pytest.approx(0.58, abs=0.01)  # the set 0.5 s plus the found 0.08 s
    assert res.report["camera_positions"]["rmse_xyz"] < 0.03
    assert res.report["cp_stats"]["rmse_xyz"] < 0.03
    # without GCPs the back-and-forth lines still show it
    res = adjust(recon, None, AdjustSettings(**SETTINGS, lever_arm=tuple(LEVER), estimate_time_offset=True))
    assert res.report["offsets"]["time_offset_s"] == pytest.approx(0.08, abs=0.015)


def test_lever_arm_not_estimated_in_nadir_block(perturbed_survey):
    from topolux.ba import AdjustSettings, adjust

    recon, control = _survey_with(perturbed_survey, lever=LEVER)
    res = adjust(recon, control, AdjustSettings(**SETTINGS, lever_arm=tuple(LEVER), estimate_lever_arm=True))
    off = res.report["offsets"]
    assert not off["lever_arm_estimated"] and "nadir" in off["notes"][0]
    assert res.report["positions"]["lever_arm"] == pytest.approx(list(LEVER))
    res = adjust(recon, None, AdjustSettings(refine_intrinsics=("f",), estimate_lever_arm=True))
    assert not res.report["offsets"]["lever_arm_estimated"] and "GCPs" in res.report["offsets"]["notes"][0]


def test_fit_offsets_recovers_and_separates():
    from topolux.ba.offsets import fit_offsets

    rng = np.random.default_rng(2)
    n = 40
    R = _rodrigues(rng.normal(0, 0.6, (n, 3)))  # strongly varied attitude
    heading = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    v = np.c_[8.0 * heading, rng.normal(0, 0.5, n), np.zeros(n)]
    A = rng.normal(0, 50, (n, 3))
    P = A + np.einsum("nji,j->ni", R, LEVER) - v * 0.05 + rng.normal(0, 0.005, (n, 3))
    fit = fit_offsets(R, A, P, np.full((n, 3), 0.01), v)
    np.testing.assert_allclose(fit.d_lever, LEVER, atol=0.01)
    assert fit.d_time == pytest.approx(0.05, abs=0.002) and not fit.correlated
    # a camera fixed to an airframe turning with the lines: x moves like the timing offset
    R2 = np.array([np.diag([h, h, 1.0]) for h in heading])
    P2 = A + np.einsum("nji,j->ni", R2, LEVER) - v * 0.05
    fit2 = fit_offsets(R2, A, P2, np.full((n, 3), 0.01), v)
    assert 0 in fit2.correlated and not fit2.lever_axes[0]


# --- parameter precision (covariance of the adjusted parameters) -------------------------------------------------


@pytest.fixture(scope="module")
def adjusted(truth):
    return solve(perturbed(truth), BundleOptions(huber=0)).problem


def test_precision_matches_noise(truth, adjusted):
    from topolux.ba.covariance import estimate, position_stats

    est = estimate(adjusted, BundleOptions(huber=0))
    assert est["datum"] == "positions or control points"
    assert est["sigma0"] == pytest.approx(0.3, rel=0.1)  # the image noise of block_scene
    cam = est["intrinsics"][0]
    s = cam["sigma"]
    assert set(s) == {"fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"}
    assert 0 < s["fx"] < 10
    assert abs(adjusted.intr[0, 0] - TRUE_INTR[0]) < 4 * s["fx"]  # the true error lies inside the estimate
    corr = np.asarray(cam["correlation"])
    np.testing.assert_allclose(np.diag(corr), 1.0, atol=1e-9)
    assert np.all(np.abs(corr) <= 1 + 1e-9)
    assert all(abs(r) > 0.9 for _, _, r in cam["high_correlation"])
    stats = position_stats(est["pose_rows"])
    assert stats["n"] == len(adjusted.R)
    err = np.abs(adjusted.centers() - truth.centers())
    rows = np.asarray(est["pose_rows"])
    sig = rows[:, 1:4]
    assert 0 < stats["mean"]["x"] < 0.02  # the 2 cm position priors bound it
    assert np.sqrt(np.mean((err / sig) ** 2)) < 4


@pytest.mark.skipif(not accel.native_available(), reason="compiled core not built")
def test_precision_native_matches_numpy(adjusted):
    from topolux.ba.covariance import covariance_columns

    cols = np.arange(0, 6 * len(adjusted.R) + 9)
    a = covariance_columns(adjusted, cols, BundleOptions(huber=0), native=True)
    b = covariance_columns(adjusted, cols, BundleOptions(huber=0), native=False)
    assert a["valid_obs"] == b["valid_obs"]
    ca, cb = a["columns"], b["columns"]
    np.testing.assert_allclose(np.diag(ca), np.diag(cb), rtol=1e-5)  # the variances behind every sigma
    # The system has a condition number near 1e10, so rounding in a different summation order moves each
    # covariance by about 1e-16 x 1e10 of the scale of its two parameters. Compare on that scale (correlation
    # units): a fixed absolute tolerance fails on small covariances between parameters with large variances.
    scale = np.sqrt(np.outer(np.diag(cb), np.diag(cb)))
    assert np.max(np.abs(ca - cb) / scale) < 2e-5
    np.testing.assert_array_equal(a["free"], b["free"])


@pytest.mark.skipif(not accel.native_available(), reason="compiled core not built")
def test_precision_iterative_matches_dense(adjusted):
    from topolux.ba.covariance import covariance_columns

    cols = np.arange(0, 6 * len(adjusted.R) + 9)
    pcg = covariance_columns(adjusted, cols, BundleOptions(huber=0, dense_max_dim=0), native=True)
    dense = covariance_columns(adjusted, cols, BundleOptions(huber=0), native=True)
    assert pcg["solver"] != dense["solver"]
    scale = np.abs(dense["columns"]).max()
    assert np.abs(pcg["columns"] - dense["columns"]).max() < 1e-4 * scale


def test_precision_free_gauge(truth):
    from topolux.ba.covariance import estimate

    p = perturbed(truth, seed=6)
    p.center_prior[:] = np.nan
    p.center_sigma[:] = np.nan
    est = estimate(solve(p, BundleOptions(huber=0)).problem, BundleOptions(huber=0))
    assert est["datum"] == "first camera"
    assert est["sigma0"] == pytest.approx(0.3, rel=0.15)
    assert est["intrinsics"][0]["sigma"]["fx"] > 0


def test_adjust_report_has_precision(perturbed_survey):
    rep = json.loads(perturbed_survey.artifacts["accuracy_final"].read_text())
    assert rep["precision"]["sigma0"] > 0 and rep["precision"]["positions"]["n"] > 0
    assert len(rep["precision"]["cameras"]) == rep["precision"]["positions"]["n"]
    row = rep["intrinsics"][0]
    assert row["sigma"]["fx"] > 0 and len(row["correlation"]) == 9


@pytest.mark.parametrize("native", [True, False])
def test_precision_with_unseen_pose(adjusted, native):
    from topolux.ba.covariance import estimate

    if native and not accel.native_available():
        pytest.skip("compiled core not built")
    p = adjusted.select_observations(adjusted.obs_pose != 3)  # a pose with no tie points makes it singular
    est = estimate(p, BundleOptions(huber=0), native=native)
    assert est["weak_poses"] == 1 and "error" not in est
    assert est["intrinsics"][0]["sigma"]["fx"] > 0


# -- manual tie points ---------------------------------------------------------


def test_manual_tie_points(perturbed_survey):
    """A point marked in the photos without coordinates ties them and is placed by the adjustment."""
    from topolux.ba import AdjustSettings, adjust
    from topolux.core.model import ControlObservation, ControlPoint, ControlSet, Reconstruction

    ctx = perturbed_survey
    recon = Reconstruction.load(ctx.artifacts["georef"])
    control = ControlSet.load(ctx.artifacts["control"])
    cp = next(n for n, p in control.points.items() if p.role == "cp")
    truth = control.points[cp].xyz.copy()
    obs = [ControlObservation("MTP1", o.image, o.uv) for o in control.observations_of(cp)]
    control.points["MTP1"] = ControlPoint("MTP1", [None, None, None], (0.0, 0.0, 0.0), "mtp")
    control.observations += obs
    assert not control.points["MTP1"].surveyed and "MTP1" not in control.surveyed().points
    res = adjust(recon, control, AdjustSettings(refine_intrinsics=("f", "pp", "k1", "k2")))
    rows = {r["name"]: r for r in res.report["mtp_residuals"]}
    row = rows["MTP1"]
    assert row["views"] == len(obs) >= 2 and row["reproj_px"] < 1.0
    # the tie point lands where the surveyed check point is, without being told its coordinates
    assert np.allclose([row["x"], row["y"], row["z"]], truth, atol=0.05)
    assert "MTP1" not in res.report.get("control_not_triangulated", [])
    assert res.report["cp_stats"]["rmse_xyz"] < 0.03


def test_gcp_marks_stay_in_the_adjustment(perturbed_survey):
    """GCP marks above the outlier limit after a round stay in: every GCP keeps its marks and its residual."""
    import dataclasses

    from topolux.ba import AdjustSettings, adjust
    from topolux.core.model import ControlObservation, ControlSet, Reconstruction

    ctx = perturbed_survey
    recon = Reconstruction.load(ctx.artifacts["georef"])
    for im in recon.images.values():  # consumer GNSS: the GCPs alone hold the model
        im.prior = dataclasses.replace(im.prior, sigma=(2.0, 2.0, 3.0))
    control = ControlSet.load(ctx.artifacts["control"])
    rng = np.random.default_rng(3)
    marks = []
    for o in control.observations:  # marks 2.5 to 3.5 px off, above 4 x the 0.5 px GCP sigma
        a = rng.uniform(0, 2 * np.pi)
        r = rng.uniform(2.5, 3.5) if control.points[o.point].role == "gcp" else 0.0
        marks.append(ControlObservation(o.point, o.image, (o.uv[0] + r * np.cos(a), o.uv[1] + r * np.sin(a))))
    control.observations = marks
    res = adjust(recon, control, AdjustSettings(refine_intrinsics=("f", "pp", "k1", "k2"), rounds=2))
    rep = res.report
    gcps = [n for n, p in control.points.items() if p.role == "gcp"]
    rows = {r["name"]: r for r in rep["gcp_residuals"]}
    assert sorted(rows) == sorted(gcps)
    for n in gcps:
        assert rows[n]["used"] and rows[n]["views"] == len(control.observations_of(n)) >= 2
    assert rep["gcp_stats"]["n"] == len(gcps) and "gcp_not_used" not in rep
    assert rep["positions"]["used"] is False
    assert rep["cp_stats"]["rmse_xyz"] < 0.5


def test_gcp_without_marks_is_not_counted(perturbed_survey):
    """A GCP whose marks are left out of the adjustment gets no zero residual and is not in the GCP RMSE."""
    import importlib

    from topolux.ba import AdjustSettings
    from topolux.core.model import ControlSet, Reconstruction

    A = importlib.import_module("topolux.ba.adjust")
    ctx = perturbed_survey
    recon = Reconstruction.load(ctx.artifacts["georef"])
    control = ControlSet.load(ctx.artifacts["control"])
    gone = sorted(n for n, p in control.points.items() if p.role == "gcp")[0]
    build = A.build_problem

    def without(recon_, control_, s, inliers=None):  # the problem as if all marks of one GCP had been dropped
        prob, lay = build(recon_, control_, s, inliers)
        j = lay.gcp_first + lay.gcp_names.index(gone)
        keep = prob.obs_point != j
        lay.obs_image, lay.obs_key = lay.obs_image[keep], lay.obs_key[keep]
        return prob.select_observations(keep), lay

    A.build_problem = without
    try:
        rep = A.adjust(recon, control, AdjustSettings(refine_intrinsics=("f", "pp"), rounds=1)).report
    finally:
        A.build_problem = build
    rows = {r["name"]: r for r in rep["gcp_residuals"]}
    assert rep["gcp_not_used"] == [gone]
    assert rows[gone]["used"] is False and rows[gone]["views"] >= 2
    assert abs(rows[gone]["dz"]) + abs(rows[gone]["dx"]) > 0  # from its own marks, not its coordinates
    assert rep["gcp_stats"]["n"] == len(rows) - 1


def test_positions_kept_when_gcps_lie_on_a_line(perturbed_survey):
    import dataclasses

    from topolux.ba.adjust import positions_auto
    from topolux.core.model import ControlSet, Reconstruction

    ctx = perturbed_survey
    recon = Reconstruction.load(ctx.artifacts["georef"])
    for im in recon.images.values():
        im.prior = dataclasses.replace(im.prior, sigma=(2.0, 2.0, 3.0))
    control = ControlSet.load(ctx.artifacts["control"])
    gcps = sorted(n for n, p in control.points.items() if p.role == "gcp")
    assert not positions_auto(recon, control)[0]
    a, b = control.points[gcps[0]].xyz, control.points[gcps[1]].xyz
    for k, n in enumerate(gcps[2:], 2):  # every other GCP moved onto the line through the first two
        control.points[n].xyz = a + (b - a) * k + np.array([0.0, 0.0, control.points[n].xyz[2] - a[2]])
    used, why = positions_auto(recon, control)
    assert used and "line" in why


def test_adjustment_warnings():
    from topolux.stages.adjust import adjustment_warnings

    before = {"cp_stats": {"n": 3, "rmse_xy": 0.10, "rmse_z": 0.25}}
    good = {"cp_stats": {"n": 3, "rmse_xy": 0.05, "rmse_z": 0.08}, "rounds": [{"termination": "function_tolerance"}],
            "intrinsics": [{"label": "cam", "before": {"fx": 1000.0}, "after": {"fx": 1010.0}}]}
    assert adjustment_warnings(before, good) == []
    bad = {"cp_stats": {"n": 3, "rmse_xy": 0.15, "rmse_z": 2.3}, "gcp_not_used": ["4", "5"],
           "rounds": [{"termination": "max_iterations", "iterations": 50}],
           "intrinsics": [{"label": "cam", "before": {"fx": 1000.0}, "after": {"fx": 1130.0}}]}
    w = adjustment_warnings(before, bad)
    assert len(w) == 4
    assert any("4, 5" in x for x in w) and any("iteration limit" in x for x in w)
    assert any("vertical check point RMSE" in x for x in w) and any("+13.0 %" in x for x in w)
    near = {"cp_stats": {"n": 3, "rmse_xy": 0.05, "rmse_z": 0.08},
            "intrinsics": [{"label": "cam", "before": {"fx": 900.0}, "after": {"fx": 1010.0}, "nominal_fx": 1000.0}]}
    assert adjustment_warnings(before, near) == []  # moved back near the photo metadata value
    near["intrinsics"][0]["nominal_fx"] = 1200.0
    assert any("photo metadata gives 1200.00 px" in x for x in adjustment_warnings(before, near))
    capped = {"rounds": [{"termination": "function_tolerance", "iterations": 12, "pcg_limit": 500,
                          "linear_solves_at_limit": 7}]}
    assert any("step limit (500) in 7 of 12" in x for x in adjustment_warnings(before, capped))


def test_pcg_step_limit(truth):
    """The PCG limit defaults to the size of the reduced system and the summary counts solves cut at it."""
    if not accel.native_available():
        pytest.skip("compiled solver not available")
    auto = solve(perturbed(truth), BundleOptions(dense_max_dim=10, max_iterations=30), native=True)
    assert auto.summary["solver"] == "iterative_schur"
    assert auto.summary["pcg_limit"] == 500 and auto.summary["linear_solves_at_limit"] == 0
    assert abs(auto.problem.intr[0, 0] / TRUE_INTR[0] - 1) < 0.005
    cut = solve(perturbed(truth), BundleOptions(dense_max_dim=10, max_iterations=5, pcg_max_iterations=3), native=True)
    assert cut.summary["pcg_limit"] == 3 and cut.summary["linear_solves_at_limit"] > 0


def test_worse_adjustment_is_not_used(perturbed_survey, monkeypatch, tmp_path):
    """Check points clearly worse after the adjustment: the later steps take the georeferenced model."""
    import importlib

    from topolux.stages.adjust import AdjustStage

    S = importlib.import_module("topolux.stages.adjust")
    ctx = perturbed_survey
    real = S.adjust

    def worse(*a, **k):
        res = real(*a, **k)
        res.report["cp_stats"] = dict(res.report["cp_stats"], rmse_z=3.0, rmse_xy=2.0)
        return res

    monkeypatch.setattr(S, "adjust", worse)
    monkeypatch.setattr(ctx, "stage_dir", lambda name: tmp_path)
    out = AdjustStage().run(ctx)
    assert out["oriented"] == ctx.artifact("georef")
    acc = json.loads(out["accuracy_final"].read_text())
    assert acc["adjusted"] is False and acc["adjustment_rejected"]["cp_stats"]["rmse_z"] == 3.0
    assert any("was not used" in w for w in acc["warnings"])
    monkeypatch.setattr(ctx.config.adjust, "reject_worse", False)
    kept = AdjustStage().run(ctx)
    assert kept["oriented"] != ctx.artifact("georef")
    assert json.loads(kept["accuracy_final"].read_text())["adjusted"] is True

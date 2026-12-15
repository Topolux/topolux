"""Camera rigs: sensor constants in the bundle adjustment, frame grouping, presets."""

import numpy as np
import pytest
from topolux import accel
from topolux.ba import BundleOptions, BundleProblem, solve
from topolux.ba import rig as barig
from topolux.ba._numpy import _project, _rodrigues
from topolux.core import rig as corerig
from topolux.core.config import RigSection, RigSensor

INTR = np.array([1200.0, 1200.0, 640.0, 480.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0])
W, H = 1280, 960
SENSORS = (("nadir", 0, 0, 0), ("forward", 45, 0, 0), ("backward", -45, 0, 0), ("left", 0, -45, 0),
           ("right", 0, 45, 0))
OFFSETS = {"nadir": (0, 0, 0), "forward": (0, -0.08, 0.02), "backward": (0, 0.08, 0.02), "left": (-0.08, 0, 0.02),
           "right": (0.08, 0, 0.02)}


def rig_scene(nx=6, ny=3, seed=0, noise_px=0.3, n_points=1500):
    """Five-camera oblique head over ground with blocks of houses; one pose per photo, exact."""
    rng = np.random.default_rng(seed)
    nadir = np.diag([1.0, -1.0, -1.0])  # image right = east, image down = south, view down
    Rs_true = {}
    for name, o, p, k in SENSORS:
        Rs, ts = corerig.sensor_constants((o, p, k), OFFSETS[name])
        Rs_true[name] = (Rs, ts)
    R, t, cam, names, frames, C = [], [], [], [], [], []
    for i in range(nx):
        for j in range(ny):
            c = np.array([i * 25.0, j * 35.0, 80.0])
            Rf = _rodrigues(rng.normal(0, 0.02, (1, 3)))[0] @ nadir
            tf = -Rf @ c
            fr = {}
            for s, (name, *_rest) in enumerate(SENSORS):
                Rs, ts = Rs_true[name]
                fr[name] = len(R)
                R.append(Rs @ Rf)
                t.append(Rs @ tf + ts)
                cam.append(s)
                names.append(name)
                C.append(c)
            frames.append(fr)
    R, t = np.array(R), np.array(t)
    X = np.c_[rng.uniform(-60, 25 * nx + 60, n_points), rng.uniform(-60, 35 * ny + 60, n_points),
              np.zeros(n_points)]
    houses = rng.uniform(0, 1, n_points) < 0.4  # points on house walls and roofs
    X[houses, 2] = rng.uniform(0, 12, houses.sum())
    op, pt, uv = [], [], []
    for i in range(len(R)):
        n = len(X)
        u, ok = _project(np.repeat(R[i:i + 1], n, 0), np.repeat(t[i:i + 1], n, 0), np.repeat(INTR[None, :9], n, 0),
                         np.repeat(INTR[None, 9:], n, 0), X, np.zeros((n, 3)), np.zeros((n, 3)))
        depth = np.einsum("j,nj->n", R[i][2], X) + t[i][2]
        ok &= (u[:, 0] > 0) & (u[:, 0] < W) & (u[:, 1] > 0) & (u[:, 1] < H) & (depth < 250)
        for j in np.flatnonzero(ok):
            op.append(i)
            pt.append(j)
            uv.append(u[j])
    uv = np.array(uv) + rng.normal(0, noise_px, (len(uv), 2))
    counts = np.bincount(pt, minlength=len(X))
    keep = counts[pt] >= 3
    intr = np.repeat(INTR[None], len(SENSORS), 0)
    prob = BundleProblem(R, t, intr, np.array(cam), X, np.array(op)[keep], np.array(pt)[keep], uv[keep], 1.0,
                         center_prior=np.array(C), center_sigma=np.full((len(C), 3), 0.03))
    return prob, frames, Rs_true


def perturb(truth, seed=1):
    rng = np.random.default_rng(seed)
    p = truth.copy()
    p.R[:] = _rodrigues(rng.normal(0, 0.004, (len(p.R), 3))) @ p.R
    p.t[:] += rng.normal(0, 0.15, p.t.shape)
    p.X[:] += rng.normal(0, 0.2, p.X.shape)
    return p


@pytest.fixture(scope="module")
def scene():
    return rig_scene()


def _rig(p, frames):
    return barig.to_frames(p, frames, "nadir")


def test_rig_problem_shape(scene):
    truth, frames, _ = scene
    rp, m = _rig(truth, frames)
    assert len(rp.R) == len(frames)
    assert len(rp.sensor_R) == 4 and m.n_rigged == 4 * len(frames)
    assert rp.sensor_dim == 6
    # at the true poses the averaged constants are the true ones and the photos come back unchanged
    back = barig.expand(rp, m, truth)
    np.testing.assert_allclose(back.R, truth.R, atol=1e-9)
    np.testing.assert_allclose(back.t, truth.t, atol=1e-9)
    np.testing.assert_array_equal(back.obs_pose, truth.obs_pose)


def test_rig_recovers_sensor_constants(scene):
    truth, frames, Rs_true = scene
    rp, m = _rig(perturb(truth), frames)
    res = solve(rp, BundleOptions(max_iterations=60))
    out = res.problem
    for k, name in enumerate(m.sensor_names):
        Rs, ts = Rs_true[name]
        ang = float(barig._angle_deg(out.sensor_R[k] @ Rs.T))
        assert ang < 0.02, (name, ang)
        c_est = -out.sensor_R[k].T @ out.sensor_t[k]
        c_true = -Rs.T @ ts
        assert np.linalg.norm(c_est - c_true) < 0.03, (name, c_est, c_true)
    assert np.median(res.errors) < 0.6


@pytest.mark.skipif(not accel.native_available(), reason="compiled core not built")
def test_rig_native_matches_numpy(scene):
    truth, frames, _ = scene
    small = truth.select_observations(np.isin(truth.obs_pose, np.arange(5 * 6)))
    rp, m = _rig(perturb(small), frames[:6])
    rp.pose_free[:] = 1
    o = BundleOptions(max_iterations=8)
    a = solve(rp, o, native=True)
    b = solve(rp, o, native=False)
    assert a.summary["reduced_dim"] == b.summary["reduced_dim"] == 6 * len(rp.R) + 9 * len(rp.intr) + 24
    np.testing.assert_allclose(a.problem.sensor_t, b.problem.sensor_t, atol=2e-5)
    np.testing.assert_allclose(a.problem.sensor_R, b.problem.sensor_R, atol=2e-7)
    np.testing.assert_allclose(a.problem.X, b.problem.X, atol=2e-4)
    np.testing.assert_allclose(a.errors, b.errors, atol=1e-4, equal_nan=True)


def test_rig_beats_independent_photos(scene):
    """With the constants shared, poses of a weakly seen sensor are tied to the frame."""
    truth, frames, _ = scene
    p0 = perturb(truth, seed=3)
    rp, m = _rig(p0, frames)
    rig_res = solve(rp, BundleOptions(max_iterations=60))
    ind = solve(p0, BundleOptions(max_iterations=60))
    back = barig.expand(rig_res.problem, m, truth)

    def pos_err(p):
        return np.sqrt(np.mean(np.sum((p.centers() - truth.centers()) ** 2, axis=1)))

    def pt_err(p):
        return np.sqrt(np.mean(np.sum((p.X - truth.X) ** 2, axis=1)))

    assert pos_err(back) < pos_err(ind.problem)
    assert pt_err(rig_res.problem) <= 1.05 * pt_err(ind.problem)


def test_sensor_prior_and_fixed(scene):
    truth, frames, Rs_true = scene
    nominal = {n: Rs_true[n] for n in Rs_true if n != "nadir"}
    rp, m = barig.to_frames(perturb(truth), frames, "nadir", nominal=nominal, fixed=True)
    assert rp.sensor_dim == 0
    res = solve(rp, BundleOptions(max_iterations=40))
    for k, n in enumerate(m.sensor_names):
        np.testing.assert_allclose(res.problem.sensor_R[k], Rs_true[n][0], atol=1e-12)
    rp2, _ = barig.to_frames(perturb(truth), frames, "nadir", nominal=nominal, rotation_sigma_deg=0.01,
                             offset_sigma_m=0.001)
    assert np.isfinite(rp2.sensor_sigma).all()
    r2 = solve(rp2, BundleOptions(max_iterations=40))
    assert r2.summary["final_cost"] < r2.summary["initial_cost"]


def test_rig_precision_has_sensors(scene):
    from topolux.ba.covariance import estimate

    truth, frames, _ = scene
    rp, m = _rig(perturb(truth), frames)
    res = solve(rp, BundleOptions(max_iterations=40))
    est = estimate(res.problem, BundleOptions())
    assert len(est["sensors"]) == 4
    for s in est["sensors"]:
        assert all(v is not None and v < 0.05 for v in s["rotation_deg"])
        assert all(v is not None and v < 0.05 for v in s["offset_m"])
    rows = barig.sensor_report(res.problem, m, est["sensors"])
    by = {r["sensor"]: r for r in rows}
    assert abs(by["forward"]["angle_deg"] - 45) < 0.1
    assert abs(by["left"]["rotation_deg"][1] + 45) < 0.1


def test_opk_round_trip():
    for o, p, k in [(10, 20, 30), (-45, 0, 0), (0, 45, 90), (5, -30, -170)]:
        M = corerig.matrix_from_opk(o, p, k)
        np.testing.assert_allclose(corerig.opk_from_matrix(M), (o, p, k), atol=1e-9)
        np.testing.assert_allclose(M @ M.T, np.eye(3), atol=1e-12)


def _names(n=4):
    return [f"{s}/IMG_{i:04d}.JPG" for s in ("nadir", "forward", "left") for i in range(n)]


def test_plan_by_name():
    names = _names()
    times = {n: 100.0 + int(n[-8:-4]) * 2.0 for n in names}
    pl = corerig.plan(names, times, RigSection())
    assert pl.active and pl.frames_by == "name" and pl.frames == 4 and pl.complete_frames == 4
    assert pl.sensors == ["forward", "left", "nadir"]
    assert pl.frame_of["nadir/IMG_0002.JPG"] == pl.frame_of["left/IMG_0002.JPG"]


def test_plan_auto_needs_matching_times():
    names = _names()
    times = {n: (0 if n.startswith("nadir") else 5000.0) + int(n[-8:-4]) * 2.0 for n in names}
    assert not corerig.plan(names, times, RigSection()).active  # two flights with the same numbering
    assert corerig.plan(names, times, RigSection(mode="on")).active
    assert not corerig.plan(names, times, RigSection(mode="off")).active


def test_plan_by_time():
    names = [f"{s}/{s[0].upper()}{i * 7 + k:05d}.jpg" for k, s in enumerate(("nadir", "forward", "left"))
             for i in range(5)]
    times = {n: 50.0 + int(n.split("/")[0] != "nadir") * 0.02 + (int(n[-9:-4]) // 7) * 3.0 for n in names}
    pl = corerig.plan(names, times, RigSection())
    assert pl.active and pl.frames_by == "time" and pl.frames == 5 and pl.complete_frames == 5


def test_plan_presets_and_sensor_list():
    names = [f"cam{c}/{i:03d}.jpg" for c in range(1, 4) for i in range(5)]
    cfg = RigSection(sensors=[RigSensor(name="nadir", folder="cam1"), RigSensor(name="left", folder="cam2",
                                                                               rotation_deg=[0, -45, 0])])
    pl = corerig.plan(names, {}, cfg)
    assert pl.active and set(pl.sensors) == {"nadir", "left"}
    assert "cam3/000.jpg" not in pl.sensor_of
    pl2 = corerig.plan(names, {}, RigSection(preset="dji-p1-smart-oblique"))
    assert not pl2.active and pl2.oblique
    with pytest.raises(ValueError):
        corerig.plan(names, {}, RigSection(preset="nope"))
    nom = corerig.nominal(RigSection(preset="oblique-5x45"), ["nadir", "left", "right"], "nadir")
    Rs, ts = nom["left"]
    view = Rs.T @ np.array([0, 0, 1.0])  # left camera's viewing direction in the nadir camera's axes
    assert view[0] < -0.7 and view[2] > 0.7
    np.testing.assert_allclose(ts, 0)


def test_preset_keeps_other_folders_out_of_the_rig():
    """A second, high nadir flight in its own folder stays out of the five-camera rig."""
    names = [f"{s}/IMG_{i:04d}.JPG" for s in ("nadir", "forward", "backward", "left", "right") for i in range(1, 5)]
    names += [f"high/IMG_{i:04d}.JPG" for i in range(1, 7)]  # the same numbering as the rig photos
    pl = corerig.plan(names, {}, RigSection(preset="oblique-5x45"))
    assert pl.active and len(pl.sensors) == 5 and pl.complete_frames == 4
    assert not any(n.startswith("high/") for n in pl.sensor_of)
    # folders named otherwise: every sub folder is a camera, as without a preset
    other = [n.replace("nadir/", "cam1/").replace("forward/", "cam2/") for n in names if n[:4] in ("nadi", "forw")]
    assert set(corerig.plan(other, {}, RigSection(preset="oblique-5x45", mode="on")).sensors) == {"cam1", "cam2"}


def test_footprints_and_oblique_pairs():
    from topolux.check.footprint import camera_axes
    from topolux.sfm.pairs import footprints, oblique_pairs

    # one line of five-camera frames, 10 m apart, 40 m up; views from DJI-style gimbal angles
    looks = [(0, -90), (0, -45), (180, -45), (270, -45), (90, -45)]  # nadir, forward, backward, left, right
    xyz, view, frame = [], [], []
    for f in range(8):
        for yaw, pitch in looks:
            xyz.append([0.0, 10.0 * f, 40.0])
            view.append(camera_axes(yaw, pitch)[:, 2])
            frame.append(f)
    xyz, view, frame = np.array(xyz), np.array(view), np.array(frame)
    fp = footprints(xyz, view, np.full(len(xyz), 40.0))
    np.testing.assert_allclose(fp[1], [0, 40, 0], atol=1e-9)  # forward camera sees the ground 40 m ahead
    np.testing.assert_allclose(fp[0], [0, 0, 0], atol=1e-9)
    p = oblique_pairs(xyz, view, np.full(len(xyz), 40.0), 6)
    pairs = {tuple(x) for x in p}
    fwd = [k for k in range(len(xyz)) if k % 5 == 1]
    nad = [k for k in range(len(xyz)) if k % 5 == 0]
    # the forward photo of frame 0 sees what the nadir photo of frame 4 sees
    assert (nad[4], fwd[0]) in pairs or (fwd[0], nad[4]) in pairs
    # photos looking nearly opposite ways (two facades) are not paired
    from topolux.sfm.pairs import view_angle_ok

    a, b = camera_axes(0, -10)[:, 2], camera_axes(180, -10)[:, 2]
    v = np.array([a, b, view[0]])
    assert view_angle_ok(np.array([[0, 1], [0, 2], [1, 2]]), v).tolist() == [False, True, True]
    q = oblique_pairs(xyz, view, np.full(len(xyz), 40.0), 6, frame=frame)
    assert len(q) >= len(p)
    # directions unknown: frames still pair all their photos with the neighbouring frames
    r = oblique_pairs(xyz, np.full_like(view, np.nan), np.full(len(xyz), np.nan), 6, frame=frame)
    rp = {tuple(x) for x in r}
    assert (0, 1) in rp and (1, 7) in rp


def test_imageset_splits_rig_cameras(tmp_path):
    from topolux.io.exif import ImageMeta
    from topolux.stages.importer import build_imageset

    metas = [ImageMeta(path=str(tmp_path / s / f"IMG_{i:04d}.JPG"), width=800, height=600, make="X", model="Y",
                       focal_px=700.0, timestamp=float(i), relative_alt=40.0)
             for s in ("nadir", "left") for i in range(3)]
    names = [f"{s}/IMG_{i:04d}.JPG" for s in ("nadir", "left") for i in range(3)]
    pl = corerig.plan(names, {n: float(n[-5]) for n in names}, RigSection(mode="on"))
    iset = build_imageset(metas, tmp_path, pl)
    assert len(iset.cameras) == 2
    labels = sorted(c.label for c in iset.cameras.values())
    assert labels == ["X Y (left)", "X Y (nadir)"]
    recs = sorted(iset.images.values(), key=lambda r: r.name)
    assert recs[0].meta["rig_sensor"] == "left" and recs[0].meta["relative_alt"] == 40.0
    assert recs[0].meta["rig_frame"] == recs[3].meta["rig_frame"]
    assert len(build_imageset(metas, tmp_path).cameras) == 1


def test_rig_sample_pipeline(tmp_path):
    """Five-camera oblique sample with a second, higher nadir flight (a cadastre block).

    The rig constants come back, the high photos join the same adjustment
    outside the rig, and dense matching never pairs photos of the two heights.
    """
    pytest.importorskip("pycolmap")
    import json

    from topolux.api import Project
    from topolux.sample import SampleSpec, make_sample

    s = make_sample(tmp_path, SampleSpec(nx=2, ny=3, width=480, height=360, focal_px=525.0, flight_height=40.0,
                                         buildings=14, rig="oblique-5x45", high_nadir=100.0), threads=4)
    high = [n for n in s.names if n.startswith("high/")]
    assert len(s.names) == 30 + len(high) and len(high) >= 4
    assert (tmp_path / "images" / "forward" / "IMG_0001.JPG").exists()
    truth = {d["name"]: d for d in json.loads((tmp_path / "truth" / "rig.json").read_text())["sensors"]}
    pr = Project(tmp_path / "topolux.toml")
    pr.run(until="adjust")
    acc = json.loads((tmp_path / "topolux_out" / "adjust" / "accuracy.json").read_text())
    rig = acc["rig"]
    assert rig["enabled"] and rig["reference"] == "nadir" and rig["photos_tied"] >= 20
    for row in rig["sensors"]:
        want = truth[row["sensor"]]
        assert np.max(np.abs(np.subtract(row["rotation_deg"], want["rotation_deg"]))) < 0.3, row
        # six photos per sensor of 480 x 360 pixels: the offsets are known to a few centimetres, so the
        # tolerance follows their standard deviation
        sd = np.array([v or 0.0 for v in row["sigma"]["offset_m"]])
        assert np.all(np.abs(np.subtract(row["offset_m"], want["offset_m"])) < 0.1 + 4 * sd), row
        assert row["sigma"]["rotation_deg"][0] is not None
    metrics = json.loads((tmp_path / "topolux_out" / "import" / "metrics.json").read_text())
    assert metrics["rig"]["active"] and metrics["rig"]["photos"] == 30 and metrics["cameras"] == 6
    assert acc["cp_stats"]["rmse_xyz"] < 0.02
    # the high flight: every photo oriented, near its true position, never paired with a low photo
    import csv

    from topolux.core.model import Reconstruction
    from topolux.dense import sgm

    rec = Reconstruction.load(tmp_path / "topolux_out" / "adjust" / "model")
    assert len(rec.registered_ids) == len(s.names)
    true_c = {r["image"]: np.array([float(r["x"]), float(r["y"]), float(r["z"])])
              for r in csv.DictReader(open(tmp_path / "truth" / "cameras.csv"))}
    for i in rec.registered_ids:
        name = rec.images[i].name
        assert ("rig_frame" in rec.images[i].meta) != name.startswith("high/")
        assert np.linalg.norm(rec.poses[i].center + np.asarray(rec.frame.offset) - true_c[name]) < 0.3, name
    assert 0.1 < sgm.nadir_share(rec) < 0.8  # a mixed block: SGM and PatchMatch together with CUDA
    pairs = sgm.choose_pairs(rec, partners=3)
    assert pairs
    for p in pairs:
        assert rec.images[p.left].name.startswith("high/") == rec.images[p.right].name.startswith("high/")

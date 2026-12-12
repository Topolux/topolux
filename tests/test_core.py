import numpy as np
import pytest
from topolux.core.camera import distort, from_brown, project, to_brown, undistort_normalized
from topolux.core.config import Config, default_config_toml, load_config
from topolux.core.model import (
    Camera,
    ControlObservation,
    ControlPoint,
    ControlSet,
    Frame,
    ImageRecord,
    ImageSet,
    Observations,
    Pose,
    PositionPrior,
    Reconstruction,
    qvec_to_rotmat,
    rotmat_to_qvec,
)
from topolux.core.pipeline import BaseStage, Pipeline, PipelineError
from topolux.core.registry import PluginNotFound, Registry


def test_brown_roundtrip_and_undistort():
    b = to_brown("OPENCV", [1000, 1010, 500, 400, -0.1, 0.02, 0.001, -0.002])
    assert from_brown("OPENCV", b).tolist() == [1000, 1010, 500, 400, -0.1, 0.02, 0.001, -0.002]
    xn = np.random.default_rng(0).uniform(-0.6, 0.6, (500, 2))
    np.testing.assert_allclose(undistort_normalized(distort(xn, b), b), xn, atol=1e-9)
    assert to_brown("SIMPLE_RADIAL", [800, 400, 300, 0.1])[[0, 1, 4]].tolist() == [800, 800, 0.1]


def test_project_behind_camera():
    b = to_brown("PINHOLE", [100, 100, 50, 50])
    uv, z = project(np.array([[0, 0, 5.0], [0, 0, -5.0]]), np.eye(3), np.zeros(3), b)
    assert uv[0].tolist() == [50, 50] and np.isnan(uv[1]).all()


def test_qvec_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        q *= np.sign(q[0])
        np.testing.assert_allclose(rotmat_to_qvec(qvec_to_rotmat(q)), q, atol=1e-12)


def _recon():
    cam = Camera(1, "OPENCV", 100, 80, [90, 90, 50, 40, 0.01, 0, 0, 0], "cam")
    prior = PositionPrior(41.0, 29.0, 100.0, (0.02, 0.02, 0.03), "file")
    ims = {i: ImageRecord(i, f"a/{i}.jpg", f"a/{i}.jpg", 1, 100, 80, 1.5e9 + i, prior if i == 1 else None)
           for i in (1, 2)}
    poses = {1: Pose(np.eye(3), [0, 0, 1.0]), 2: Pose(qvec_to_rotmat([0.9, 0.1, 0.2, 0.3]), [1, 2, 3])}
    obs = {1: Observations(np.array([[1.0, 2.0], [3, 4]]), np.array([7, -1])),
           2: Observations(np.array([[5.0, 6.0]]), np.array([7]))}
    return Reconstruction({1: cam}, ims, poses, np.array([7]), np.array([[1.0, 2, 3]]),
                          np.array([[1, 2, 3]], np.uint8), np.array([0.5]), obs, Frame("EPSG:32635", (1.0, 2.0, 3.0)))


def test_reconstruction_roundtrip(tmp_path):
    r = _recon()
    r.save(tmp_path / "m")
    q = Reconstruction.load(tmp_path / "m")
    assert q.frame == r.frame and q.images[1].prior.sigma == (0.02, 0.02, 0.03)
    np.testing.assert_allclose(q.poses[2].R, r.poses[2].R)
    assert q.track_lengths().tolist() == [2]
    assert q.point_index(np.array([7, 8])).tolist() == [0, -1]


def test_transform_moves_poses_with_points():
    r = _recon()
    R = qvec_to_rotmat([0.8, 0.2, -0.1, 0.3])
    t = r.transform(2.5, R, np.array([10.0, -4, 7]), Frame())
    for i in r.poses:
        uv0, _ = project(r.points, r.poses[i].R, r.poses[i].t, r.cameras[1].brown)
        uv1, _ = project(t.points, t.poses[i].R, t.poses[i].t, r.cameras[1].brown)
        np.testing.assert_allclose(uv0, uv1, atol=1e-9)


def test_imageset_and_control_roundtrip(tmp_path):
    r = _recon()
    s = ImageSet(r.cameras, r.images, "/x")
    s.save(tmp_path / "i.json")
    assert ImageSet.load(tmp_path / "i.json").by_name()["a/1.jpg"].prior.lat == 41.0
    cs = ControlSet("EPSG:32635", {"A": ControlPoint("A", [1, 2, 3], role="cp")},
                    [ControlObservation("A", "a/1.jpg", (1.0, 2.0))])
    cs.save(tmp_path / "c.json")
    c2 = ControlSet.load(tmp_path / "c.json")
    assert c2.points["A"].role == "cp" and c2.observations_of("A")[0].uv == (1.0, 2.0)


def test_registry():
    reg = Registry("topolux.test_group")
    reg.register("a", 1)

    @reg.register("b")
    def b():
        return 2

    assert reg.get("a") == 1 and reg.get("b")() == 2 and reg.names() == ["a", "b"]
    with pytest.raises(PluginNotFound):
        reg.get("missing")


def test_config(tmp_path):
    p = tmp_path / "topolux.toml"
    p.write_text(default_config_toml(crs="EPSG:5254", control="gcp.csv"))
    cfg = load_config(p)
    assert cfg.crs.target == "EPSG:5254" and cfg.control.file.name == "gcp.csv"
    assert cfg.image_dir == tmp_path / "images"
    p.write_text("[dsm]\nresolutoin = 1\n")
    with pytest.raises(Exception, match="resolutoin"):
        load_config(p)


class _A(BaseStage):
    name, provides, config_sections = "a", ("x",), ("dsm",)
    runs = 0

    def run(self, ctx):
        type(self).runs += 1
        p = ctx.stage_dir("a") / "x.txt"
        p.write_text("x")
        return {"x": p}


class _B(BaseStage):
    name, requires, provides = "b", ("x",), ("y",)
    runs = 0

    def run(self, ctx):
        type(self).runs += 1
        p = ctx.stage_dir("b") / "y.txt"
        p.write_text(ctx.artifact("x").read_text() + "y")
        return {"y": p}


def test_pipeline_cache(tmp_path):
    cfg = Config(base_dir=tmp_path)
    _A.runs = _B.runs = 0
    Pipeline(cfg, [_B, _A]).run()
    Pipeline(cfg, [_B, _A]).run()
    assert (_A.runs, _B.runs) == (1, 1)
    cfg.dsm.resolution = 2.0  # a config change reruns a and everything after it
    ctx = Pipeline(cfg, [_A, _B]).run()
    assert (_A.runs, _B.runs) == (2, 2) and ctx.artifacts["y"].read_text() == "xy"
    Pipeline(cfg, [_A, _B]).run(force=["b"])
    assert (_A.runs, _B.runs) == (2, 3)
    assert Pipeline(cfg, [_A, _B]).upstream(["b"]) == ["a", "b"]


def test_pipeline_missing_input(tmp_path):
    with pytest.raises(PipelineError, match="needs"):
        Pipeline(Config(base_dir=tmp_path), [_B])

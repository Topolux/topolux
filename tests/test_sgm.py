"""SGM dense engine on a rendered nadir survey."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("cv2")

from synthetic import CRS, H0, _noise, ground_points, look_down, terrain, texture  # noqa: E402
from topolux.core.camera import project  # noqa: E402
from topolux.core.config import DenseSection  # noqa: E402
from topolux.core.model import Camera, Frame, ImageRecord, Observations, Pose, Reconstruction  # noqa: E402
from topolux.dense import sgm  # noqa: E402
from topolux.dense.base import DenseInput  # noqa: E402
from topolux.georef.helmert import Similarity  # noqa: E402

W, H = 640, 480
BROWN = np.array([520.0, 520.0, 320.3, 239.6, -0.04, 0.008, 0.0004, -0.0002, 0, 0, 0, 0])


def colour(x, y):
    rgb = texture(x, y) * 0.5 + 64
    n = 90 * _noise(x, y)[..., None] + 50 * _noise(x * 3.7 + 5, y * 3.7 - 2)[..., None]
    return np.clip(rgb + n, 0, 255)


def nadir_scene(root, nx=3, ny=3, spacing=9.0, height=35.0, flip_rows=True):
    """Nadir block; every second strip flown the other way (yaw + 180 degrees)."""
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    cam = Camera(1, "OPENCV", W, H, BROWN[:8], "test")
    recon = Reconstruction(cameras={1: cam}, frame=Frame(CRS, (0.0, 0.0, 0.0)))
    gx, gy = np.meshgrid(np.linspace(-8, 26, 70), np.linspace(-8, 26, 70))
    pts = np.stack([gx.ravel(), gy.ravel(), terrain(gx.ravel(), gy.ravel())], 1)
    recon.points = pts
    recon.point_ids = np.arange(len(pts), dtype=np.int64) + 1
    recon.colors = colour(pts[:, 0], pts[:, 1]).astype(np.uint8)
    recon.errors = np.zeros(len(pts))
    k = 0
    for j in range(ny):
        for i in range(nx):
            k += 1
            C = np.array([i * spacing, j * spacing * 0.8, H0 + height + 0.2 * k])
            yaw = 0.03 * k + (np.pi if flip_rows and j % 2 else 0.0)
            R = look_down(yaw)
            p = ground_points(R, C, W, H, BROWN)
            img = colour(p[:, 0], p[:, 1]).reshape(H, W, 3).astype(np.uint8)
            name = f"IMG_{k:04d}.JPG"
            Image.fromarray(img).save(img_dir / name, quality=95)
            recon.images[k] = ImageRecord(k, name, name, 1, W, H)
            pose = Pose(R, -R @ C)
            recon.poses[k] = pose
            uv, z = project(pts, pose.R, pose.t, BROWN)
            ok = (z > 0) & (uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H)
            recon.observations[k] = Observations(uv[ok], recon.point_ids[ok])
    return recon, img_dir


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    return nadir_scene(tmp_path_factory.mktemp("sgm"))


def test_nadir_share_and_pairs(scene):
    recon, _ = scene
    assert sgm.nadir_share(recon) == 1.0
    pairs = sgm.choose_pairs(recon, partners=2)
    assert len(pairs) >= 9
    for p in pairs:
        assert sgm.MIN_ANGLE <= p.angle <= sgm.MAX_ANGLE
        assert p.shared >= 30
    covered = {p.left for p in pairs} | {p.right for p in pairs}
    assert covered == set(recon.registered_ids)
    local = Reconstruction(cameras=recon.cameras, images=recon.images, poses=recon.poses)
    assert sgm.nadir_share(local) == 0.0  # no georeferenced frame: no up direction


def test_rectify_and_disparity_range(scene):
    recon, img_dir = scene
    scales = {i: (1.0, 1.0, W, H) for i in recon.registered_ids}
    # 1 and 2 are neighbours in a strip, 1 and 4 across strips flown the other way
    for a, b in ((1, 2), (2, 1), (1, 4), (4, 1)):
        rect = sgm.rectify(recon, a, b, scales)
        assert rect is not None
        k = 1 if rect.vertical else 0
        assert rect.P2[k, 3] < 0  # swapped where needed: disparities are positive
        lo, hi = sgm.disparity_range(recon, rect)
        assert 0 < lo < hi
        # tie points fall on the same rectified row (or column) in both images
        idx = np.intersect1d(sgm.points_seen(recon, rect.left), sgm.points_seen(recon, rect.right))
        Xr = sgm.to_rectified(recon, rect, recon.points[idx])
        Xh = np.concatenate([Xr, np.ones((len(Xr), 1))], 1)
        o = 1 - k
        assert np.allclose(Xh @ rect.P1[o] / Xr[:, 2], Xh @ rect.P2[o] / Xr[:, 2], atol=1e-6)


@pytest.mark.parametrize("native", [False, True])
def test_voxel_fusion_support(native):
    from topolux import accel

    if native and not accel.native_available():
        pytest.skip("compiled core not built")
    old = accel.using_native()
    accel.set_native(native)
    try:
        f = accel.voxel_fusion((0.0, 0.0, 0.0), 1.0)
        rgb = np.full((2, 3), 100, np.uint8)
        f.add_points(np.array([[0.5, 0.5, 0.5], [5.5, 5.5, 5.5]]), rgb)
        f.add_points(np.array([[0.6, 0.4, 1.4], [9.5, 9.5, 9.5], [-3.0, 0.0, 0.0]]), np.vstack([rgb, rgb[:1]]))
        assert f.pairs == 2 and f.voxels == 4  # the point below the origin is dropped
        xyz, col, sup = f.result(2)  # the voxel one higher still agrees; lone points go
        assert np.allclose(xyz, [[0.5, 0.5, 0.5], [0.6, 0.4, 1.4]]) and sup.tolist() == [2, 2]
        assert col.dtype == np.uint8 and col.shape == (2, 3)
        assert len(f.result(1)[0]) == 4
    finally:
        accel.set_native(old)


def test_voxel_fusion_twins_agree(scene):
    """The C++ fusion and its NumPy twin give the same cloud from the same disparity map."""
    import cv2
    from topolux import accel

    if not accel.native_available():
        pytest.skip("compiled core not built")
    recon, img_dir = scene
    scales = {i: (1.0, 1.0, W, H) for i in recon.registered_ids}
    rect = sgm.rectify(recon, 1, 2, scales)
    lo, hi = sgm.disparity_range(recon, rect)
    imgs = {i: np.asarray(Image.open(img_dir / recon.images[i].name)) for i in (rect.left, rect.right)}
    m = rect.maps
    left = cv2.remap(imgs[rect.left], m[0], m[1], cv2.INTER_LINEAR)
    right = cv2.remap(imgs[rect.right], m[2], m[3], cv2.INTER_LINEAR)
    gl, gr = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (left, right))
    if rect.vertical:
        gl, gr = gl.T.copy(), gr.T.copy()
    disp = sgm.sgbm_disparity(gl, gr, lo, hi)
    if rect.vertical:
        disp = disp.T.copy()
    out = []
    old = accel.using_native()
    try:
        for native in (False, True):
            accel.set_native(native)
            f = accel.voxel_fusion(recon.points.min(0) - 5, 0.2)
            n = f.add_disparity(disp, left, rect.vertical, *sgm.fusion_params(recon, rect))
            out.append((n, *f.result(1)))
    finally:
        accel.set_native(old)
    (n0, x0, c0, s0), (n1, x1, c1, s1) = out
    assert n0 == n1 > 10000
    assert x0.shape == x1.shape and np.allclose(x0, x1, atol=1e-6)
    assert np.abs(c0.astype(int) - c1).max() <= 1 and np.array_equal(s0, s1)
    err = x1[:, 2] - terrain(x1[:, 0], x1[:, 1])
    assert np.percentile(np.abs(err), 90) < 0.15


@pytest.mark.parametrize("preset", ["fast", "balanced"])
def test_sgm_engine_heights(scene, tmp_path, preset):
    recon, img_dir = scene
    inp = DenseInput(recon, Similarity.identity(), img_dir, tmp_path, None, 2, {})
    cfg = DenseSection(backend="sgm", preset=preset, max_image_size=W)
    res = sgm.SgmDense().run(inp, cfg)
    xyz = res.xyz
    inside = (xyz[:, 0] > 0) & (xyz[:, 0] < 18) & (xyz[:, 1] > 0) & (xyz[:, 1] < 14)
    assert inside.sum() > 3000
    err = xyz[inside, 2] - terrain(xyz[inside, 0], xyz[inside, 1])
    assert abs(np.median(err)) < 0.03
    assert np.percentile(np.abs(err), 90) < 0.15
    assert res.info["pairs"] >= 8 and res.info["engine"] == "sgm"
    assert res.rgb.shape == xyz.shape and res.rgb.dtype == np.uint8


def test_auto_picks_sgm_for_nadir(scene, monkeypatch):
    from topolux.stages import dense as stage

    recon, _ = scene
    calls = []

    class NoGpu:
        def gpu_usable(self):
            calls.append(1)
            return False

    monkeypatch.setattr(stage, "colmap_runner", lambda *a, **k: NoGpu())
    assert stage.pick_backend("auto", "colmap", None, recon, "balanced") == "sgm"
    assert stage.pick_backend("auto", "colmap", None, recon, "fast") == "sgm"
    assert not calls  # a nadir block never asks for COLMAP
    model = object()
    assert stage.pick_backend("auto", "colmap", model, recon, "quality") == "sgm"  # no GPU: SGM
    assert calls
    local = Reconstruction(cameras=recon.cameras, images=recon.images, poses=recon.poses, points=recon.points,
                           point_ids=recon.point_ids, observations=recon.observations)
    assert stage.pick_backend("auto", "colmap", model, local, "balanced") == "sgm"
    assert stage.pick_backend("auto", "colmap", None, Reconstruction(), "balanced") == "sparse"
    assert stage.pick_backend("colmap", "colmap", None, recon, "balanced") == "colmap"

    class Gpu(NoGpu):
        def gpu_usable(self):
            return True

    monkeypatch.setattr(stage, "colmap_runner", lambda *a, **k: Gpu())
    assert stage.pick_backend("auto", "colmap", model, recon, "balanced") == "sgm"  # nadir: SGM even with a GPU
    assert stage.pick_backend("auto", "colmap", model, recon, "quality") == "colmap"
    assert stage.pick_backend("auto", "colmap", model, local, "balanced") == "colmap"


@pytest.fixture
def textured_survey(tmp_path, monkeypatch):
    """The synthetic end-to-end survey with a rough, non-periodic ground texture."""
    pytest.importorskip("pyproj")
    import synthetic
    from test_pipeline_e2e import write_config
    from topolux.core.registry import SFM_BACKENDS

    monkeypatch.setattr(synthetic, "texture", colour)
    scene = synthetic.make_scene(tmp_path)
    synthetic.FakeSfm.scene = scene
    SFM_BACKENDS.register("fake")(synthetic.FakeSfm)
    write_config(tmp_path)
    toml = tmp_path / "topolux.toml"
    toml.write_text(toml.read_text().replace('backend = "sparse"\n', ""))  # dense.backend back to "auto"
    return tmp_path


def test_pipeline_runs_sgm(textured_survey):
    import topolux
    from synthetic import E0, N0
    from topolux.raster.geotiff import read_geotiff

    project = topolux.Project(textured_survey)
    assert project.config.dense.backend == "auto"
    ctx = project.run()
    m = ctx.metrics["dense"]
    assert m["engine"] == "sgm" and m["pairs"] >= 8 and m["points"] > 20000
    assert "image pairs" in ctx.artifacts["report"].read_text()
    dsm, geo = read_geotiff(ctx.artifacts["dsm"])
    rows, cols = np.nonzero(dsm > -9000)
    x = geo.x_left + (cols + 0.5) * geo.res - E0
    y = geo.y_top - (rows + 0.5) * geo.res - N0
    inner = (x > 2) & (x < 26) & (y > 2) & (y < 26)
    err = dsm[rows[inner], cols[inner]] - terrain(x[inner], y[inner])
    assert inner.sum() > 1000
    assert np.median(np.abs(err)) < 0.1

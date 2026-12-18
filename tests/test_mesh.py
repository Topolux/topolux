"""Meshes: DSM triangulation, face visibility, file formats, texture atlas."""

import numpy as np
import pytest
from synthetic import BROWN, H, W, make_scene, terrain, texture
from topolux import accel
from topolux.accel import _numpy
from topolux.core.model import Camera, ImageRecord, Reconstruction
from topolux.mesh import mesh_from_dsm, read_obj, read_ply, texture_mesh, write_obj, write_ply
from topolux.mesh.texture import _boxes, _pieces, connected_charts
from topolux.raster.grid import GridSpec

NADIR = np.diag([1.0, -1.0, -1.0])
PIN = np.array([100.0, 100.0, 200.0, 200.0] + [0.0] * 8)


def _box_mesh():
    dsm = np.zeros((40, 40), np.float32)
    dsm[16:24, 16:24] = 10.0
    return mesh_from_dsm(dsm, GridSpec(0.0, 40.0, 1.0, 40, 40)), dsm


def test_mesh_from_dsm_grid():
    grid = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, np.nan], [7.0, 8.0, 9.0]], np.float32)
    m = mesh_from_dsm(grid, GridSpec(10.0, 20.0, 2.0, 3, 3))
    assert m.n_vertices == 6  # corner nodes of the dropped quads are removed
    assert m.n_faces == 4  # two full quads (the NaN removes the other two)
    assert np.allclose(m.vertices[0], [11.0, 19.0, 1.0])
    assert (m.face_normals()[:, 2] > 0).all()  # all faces look up
    flat = mesh_from_dsm(np.zeros((101, 101), np.float32), GridSpec(0, 100, 1, 101, 101), max_faces=2000)
    assert flat.n_faces <= 2000
    assert flat.area() > 0.8 * 100 * 100


def test_diagonal_follows_edges():
    grid = np.array([[0.0, 0.0], [0.0, 10.0]], np.float32)
    m = mesh_from_dsm(grid, GridSpec(0, 2, 1, 2, 2))
    # the split must not run along the high corner, so one face stays flat
    assert (np.ptp(m.vertices[m.faces][:, :, 2], axis=1) == 0).sum() == 1


def _views(fn, mesh, center):
    t = -NADIR @ center
    s = np.zeros(mesh.n_faces, np.float32)
    uv = np.zeros((mesh.n_faces, 6), np.float32)
    fn(mesh.vertices, mesh.faces, PIN, NADIR, t, 400, 400, s, uv, 1.0, 0.01, 0.0)
    return s, uv


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_face_views_occlusion(backend):
    if backend == "native" and not accel.native_available():
        pytest.skip("compiled core not built")
    from topolux import _core

    fn = _numpy.face_views if backend == "numpy" else _core.face_views
    mesh, _ = _box_mesh()
    c = mesh.vertices[mesh.faces].mean(1)
    s, uv = _views(fn, mesh, np.array([0.0, 20.0, 60.0]))
    hidden = (c[:, 0] > 25.0) & (c[:, 0] < 27.0) & (np.abs(c[:, 1] - 20) < 3) & (c[:, 2] < 0.1)
    roof = (np.abs(c[:, 0] - 20) < 3) & (np.abs(c[:, 1] - 20) < 3) & (c[:, 2] > 9.9)
    far_ground = (c[:, 0] < 10) & (c[:, 2] < 0.1)
    assert hidden.any() and (s[hidden] == 0).all()
    assert (s[roof] > 0).all() and (s[far_ground] > 0).all()
    # back walls (facing +x) are not seen from x = 0
    nrm = mesh.face_normals()
    assert (s[nrm[:, 0] > 0.5] == 0).all()
    # uv are the projected corners
    from topolux.core.camera import project

    f = np.nonzero(roof)[0][0]
    p, _ = project(mesh.vertices[mesh.faces[f]], NADIR, -NADIR @ np.array([0.0, 20.0, 60.0]), PIN)
    assert np.allclose(uv[f].reshape(3, 2), p, atol=1e-3)


@pytest.mark.skipif(not accel.native_available(), reason="compiled core not built")
def test_face_views_native_matches_numpy():
    from topolux import _core

    mesh, _ = _box_mesh()
    for center in ([0.0, 20.0, 60.0], [20.0, 20.0, 40.0], [35.0, 5.0, 50.0]):
        s1, uv1 = _views(_numpy.face_views, mesh, np.array(center))
        s2, uv2 = _views(_core.face_views, mesh, np.array(center))
        agree = (s1 > 0) == (s2 > 0)
        assert agree.mean() > 0.99
        both = (s1 > 0) & (s2 > 0)
        assert np.allclose(s1[both], s2[both], rtol=1e-3)
        assert np.allclose(uv1[both], uv2[both], atol=1e-3)


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_folded_lens_model_sees_no_far_faces(backend):
    # 1 - 0.3 r^2 turns r * radial back at r = 1.054: ground far off the axis would fold into the frame
    if backend == "native" and not accel.native_available():
        pytest.skip("compiled core not built")
    from topolux import _core
    from topolux.core.camera import monotonic_r2, project

    brown = PIN.copy()
    brown[4] = -0.3
    assert abs(monotonic_r2(brown) - 1.0 / 0.9) < 0.01
    center = np.array([100.0, 100.0, 10.0])
    t = -NADIR @ center
    uv, _ = project(np.array([[105.0, 100.0, 0.0], [115.0, 100.0, 0.0]]), NADIR, t, brown)
    assert np.isfinite(uv[0]).all() and np.isnan(uv[1]).all()  # r = 0.5 and r = 1.5 (folds to 49 px)
    mesh = mesh_from_dsm(np.zeros((200, 200), np.float32), GridSpec(0.0, 200.0, 1.0, 200, 200))
    fn = _numpy.face_views if backend == "numpy" else _core.face_views
    s = np.zeros(mesh.n_faces, np.float32)
    uvs = np.zeros((mesh.n_faces, 6), np.float32)
    fn(mesh.vertices, mesh.faces, brown, NADIR, t, 400, 400, s, uvs, 1.0, 0.01, 0.0)
    c = mesh.vertices[mesh.faces].mean(1)
    r = np.hypot(c[:, 0] - center[0], c[:, 1] - center[1]) / center[2]
    assert (s[r < 0.6] > 0).all()
    assert (s[r > 1.1] == 0).all()


def test_ply_and_obj_roundtrip(tmp_path):
    mesh, _ = _box_mesh()
    mesh.colors = np.random.default_rng(0).integers(0, 255, (mesh.n_vertices, 3)).astype(np.uint8)
    write_ply(tmp_path / "m.ply", mesh)
    back = read_ply(tmp_path / "m.ply")
    assert np.allclose(back.vertices, mesh.vertices) and (back.faces == mesh.faces).all()
    assert (back.colors == mesh.colors).all()
    from topolux.mesh.mesh import Texture

    uv = np.random.default_rng(1).random((mesh.n_faces, 3, 2)).astype(np.float32)
    pages = [np.full((16, 16, 3), 200, np.uint8), np.zeros((8, 16, 3), np.uint8)]
    tex = Texture(uv, (np.arange(mesh.n_faces) % 2).astype(np.int32), pages)
    write_obj(tmp_path / "m.obj", mesh, tex, offset=(1000.0, 2000.0, 0.0), image_format="png")
    assert (tmp_path / "m.mtl").exists()
    back, buv = read_obj(tmp_path / "m.obj")
    assert np.allclose(back.vertices, mesh.vertices, atol=1e-4)
    assert back.n_faces == mesh.n_faces
    # faces are grouped by page in the file; compare as sets of (face, uv)
    key = {tuple(f): u for f, u in zip(mesh.faces.tolist(), uv)}
    assert all(np.allclose(key[tuple(f)], u, atol=2e-6) for f, u in zip(back.faces.tolist(), buv))


def test_charts_join_same_label():
    mesh, _ = _box_mesh()
    label = np.zeros(mesh.n_faces, np.int64)
    label[mesh.vertices[mesh.faces].mean(1)[:, 0] > 20] = 1
    chart = connected_charts(mesh, label)
    assert len(np.unique(chart)) == 2


def _scene_recon(scene):
    cam = Camera(1, "OPENCV", W, H, BROWN[:8])
    recon = Reconstruction(cameras={1: cam})
    for k, (name, pose) in enumerate(zip(scene.names, scene.poses), 1):
        recon.images[k] = ImageRecord(k, name, name, 1, W, H)
        recon.poses[k] = pose
    return recon


def _atlas_error(tex, mesh):
    """Median colour error of the atlas sampled at face centres against the true ground colour."""
    cen = mesh.vertices[mesh.faces].mean(1)
    uvc = tex.uv.mean(1)
    textured = np.nonzero(tex.page >= 0)[0]
    errs = []
    for f in textured[:: max(1, len(textured) // 400)]:
        page = tex.pages[tex.page[f]]
        ph, pw = page.shape[:2]
        col = page[int((1 - uvc[f, 1]) * ph), int(uvc[f, 0] * pw)].astype(float)
        errs.append(np.abs(col - texture(cen[f, 0], cen[f, 1])).mean())
    return float(np.median(errs))


def test_texture_atlas_reproduces_ground(tmp_path):
    scene = make_scene(tmp_path)
    recon = _scene_recon(scene)
    spec = GridSpec(-4.0, 32.0, 0.5, 72, 72)
    xs, ys = spec.cell_centers()
    X, Y = np.meshgrid(xs, ys)
    mesh = mesh_from_dsm(terrain(X, Y).astype(np.float32), spec)
    tex = texture_mesh(mesh, recon, image_root=tmp_path / "images", image_scale=1.0, page_size=512)
    assert tex.info["textured_faces"] > 0.9 * mesh.n_faces
    assert tex.info["charts"] < tex.info["textured_faces"] / 5  # patches, not single faces
    assert _atlas_error(tex, mesh) < 25
    write_obj(tmp_path / "out" / "mesh.obj", mesh, tex)
    assert (tmp_path / "out" / "mesh_texture_0.jpg").exists()
    # a coarser texel size gives a smaller atlas of the same ground
    coarse = texture_mesh(mesh, recon, image_root=tmp_path / "images", image_scale=1.0, page_size=512,
                          texel_size=0.4)
    pixels = sum(p.shape[0] * p.shape[1] for p in tex.pages)
    assert sum(p.shape[0] * p.shape[1] for p in coarse.pages) < 0.6 * pixels
    assert coarse.info["texel_size"] == 0.4
    assert _atlas_error(coarse, mesh) < 35


def test_winding_chart_is_cut_into_compact_pieces():
    # one chart along a thin diagonal: its box is almost all empty
    t = np.arange(400, dtype=float)
    a = np.stack([t, t], 1)
    faces_px = np.stack([a, a + [1.0, 0.0], a + [0.0, 1.0]], 1)
    chart = np.zeros(len(t), np.int64)
    k = np.ones(len(t))
    piece = _pieces(chart, faces_px, k)
    assert piece.max() > 0

    def box_pixels(p):
        lo, hi = _boxes(p, int(p.max()) + 1, faces_px)
        return float(np.prod(np.maximum(hi - lo, 1.0), 1).sum())

    assert box_pixels(piece) < 0.2 * box_pixels(chart)
    # a compact chart stays whole
    g = np.stack(np.meshgrid(np.arange(20.0), np.arange(20.0)), -1).reshape(-1, 2)
    square = np.concatenate([np.stack([g, g + [1.0, 0.0], g + [0.0, 1.0]], 1),
                             np.stack([g + [1.0, 0.0], g + [1.0, 1.0], g + [0.0, 1.0]], 1)])
    assert _pieces(np.zeros(len(square), np.int64), square, np.ones(len(square))).max() == 0


def test_colmap_poisson_engine(tmp_path):
    from topolux.core.config import MeshSection
    from topolux.mesh.engines import ColmapPoisson, MeshInput
    from topolux.sfm.colmap import ColmapRunner

    dsm = np.zeros((20, 20), np.float32)
    spec = GridSpec(0.0, 20.0, 1.0, 20, 20)
    calls = []

    def run(args, capture):
        if capture:
            return ("COLMAP 4.0 without CUDA\n  --input_path arg\n  --PoissonMeshing.depth arg\n"
                    "  --PoissonMeshing.trim arg")
        calls.append(args)
        src = args[args.index("--input_path") + 1]
        assert open(src, "rb").read(3) == b"ply"
        # a surface over the area plus a closing face far below it
        m = mesh_from_dsm(dsm, spec)
        from topolux.mesh.mesh import Mesh

        n = m.n_vertices
        below = Mesh(np.vstack([m.vertices, [[5, 5, -50], [6, 5, -50], [5, 6, -50]]]),
                     np.vstack([m.faces, [[n, n + 1, n + 2]]]))
        write_ply(args[args.index("--output_path") + 1], below)
        return ""

    cloud = np.random.default_rng(0).random((500, 3)) * [20, 20, 0]
    inp = MeshInput(dsm, spec, tmp_path, cloud)
    mesh = ColmapPoisson(ColmapRunner("colmap", run=run)).run(inp, MeshSection(backend="colmap_poisson"))
    assert calls and "--PoissonMeshing.depth" in calls[0]
    assert mesh.vertices[:, 2].min() > -1  # the face below the ground is cropped
    assert mesh.n_faces == mesh_from_dsm(dsm, spec).n_faces

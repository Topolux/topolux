"""3D drawing: ray casting and rendering kernels, snapping, photo picks, building tools, cadastre layers."""

import json

import numpy as np
import pytest
from topolux import accel
from topolux.accel import _numpy as npk
from topolux.core.model import Camera, Frame, ImageRecord, Pose, Reconstruction
from topolux.digitize import VectorStore
from topolux.draw3d import (
    MeshIndex,
    PhotoRays,
    Viewpoint,
    add_template,
    feature_edges,
    footprint,
    lock_parallel,
    lock_right_angle,
    read_textured_obj,
    rectangle,
    rectangle_through,
    render_view,
    set_heights,
    share_walls,
    square,
)
from topolux.mesh.mesh import Mesh, Texture, write_obj
from topolux.raster.grid import GridSpec
from topolux.raster.volume import HeightSurface
from topolux.sample import SampleSpec, Scene

E0, N0 = 660_000.0, 4_540_000.0
OFFSET = np.array([E0, N0, 0.0])


# ---------------------------------------------------------------------------------------------
# synthetic town: a ground grid and box buildings with known corners (absolute coordinates)


def box_faces(base: int) -> list:
    """Roof (0-3) and walls (roof 0-3 over base 4-7), outward facing."""
    f = [(0, 1, 2), (0, 2, 3)]
    for k in range(4):
        a, b = k, (k + 1) % 4
        f += [(4 + a, 4 + b, b), (4 + a, b, a)]
    return [(base + i, base + j, base + m) for i, j, m in f]


@pytest.fixture(scope="module")
def town():
    scene = Scene((-30.0, -30.0, 30.0, 30.0), SampleSpec(buildings=4, seed=3))
    xs = np.arange(-30.0, 30.01, 1.0)
    X, Y = np.meshgrid(xs, xs)
    Z = scene.ground(X, Y)
    V = [np.c_[X.ravel(), Y.ravel(), Z.ravel()]]
    n = len(xs)
    F = []
    for r in range(n - 1):
        for c in range(n - 1):
            a = r * n + c
            F += [(a, a + 1, a + n + 1), (a, a + n + 1, a + n)]
    nv = n * n
    corners = []
    for x0, y0, x1, y1, h, _ in scene.boxes:
        g0 = float(scene.ground(np.array(x0), np.array(y0)))
        xy = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        roof = [(x, y, g0 + h) for x, y in xy]
        base = [(x, y, float(scene.ground(np.array(x), np.array(y)))) for x, y in xy]
        V.append(np.array(roof + base))
        F += box_faces(nv)
        nv += 8
        corners.append(np.array(roof) + OFFSET)
    index = MeshIndex(np.concatenate(V), np.array(F), OFFSET)
    return scene, index, corners


def oblique_recon(index, k1=-0.04, rs=False):
    """A nadir photo and four 45 degree oblique photos of the town (true poses)."""
    cam = Camera(1, "OPENCV", 4000, 3000, [2400.0, 2400.0, 2000.0, 1500.0, k1, 0.01, 1e-4, -1e-4])
    rec = Reconstruction(cameras={1: cam}, frame=Frame("EPSG:32635", tuple(OFFSET)))
    views = [Viewpoint(OFFSET + [0, 0, 52], 100.0, 0.0, 89.0, 50)] + \
        [Viewpoint(OFFSET + [0, 0, 52], 75.0, yaw, 45.0, 50) for yaw in (0, 90, 180, 270)]
    for i, vp in enumerate(views, start=1):
        R = vp.rotation()
        C = vp.center - OFFSET
        rec.images[i] = ImageRecord(i, f"IMG_{i:04d}.JPG", f"IMG_{i:04d}.JPG", 1, 4000, 3000)
        rec.poses[i] = Pose(R, -R @ C)
    return rec


# ---------------------------------------------------------------------------------------------
# kernels


def wavy_mesh(n=30):
    xs = np.linspace(0, 10, n)
    X, Y = np.meshgrid(xs, xs)
    Z = np.sin(X) * np.cos(Y)
    F = []
    for r in range(n - 1):
        for c in range(n - 1):
            a = r * n + c
            F += [(a, a + 1, a + n + 1), (a, a + n + 1, a + n)]
    return np.c_[X.ravel(), Y.ravel(), Z.ravel()], np.array(F, np.int32)


def test_ray_mesh_native_matches_numpy():
    V, F = wavy_mesh()
    rng = np.random.default_rng(1)
    O = np.c_[rng.uniform(-2, 12, (400, 2)), np.full(400, 5.0)]  # noqa: E741
    D = np.c_[rng.normal(0, 0.3, (400, 2)), -np.ones(400)]
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    ref = npk.MeshRays(V, F)
    t0, f0, _ = ref.intersect(O, D, 1e-9, 1e9)
    bvh = accel.mesh_bvh(V, F)
    t1, f1, _ = bvh.intersect(O, D, 1e-9, 1e9)
    assert np.array_equal(f0, f1)
    hit = f0 >= 0
    assert hit.sum() > 150 and (~hit).sum() > 20
    assert np.allclose(t0[hit], t1[hit], atol=1e-9) and np.isnan(t1[~hit]).all()
    p = np.array([5.0, 5.0, 0.0])
    assert np.array_equal(np.sort(ref.faces_near(p, 0.8)), np.sort(bvh.faces_near(p, 0.8)))


@pytest.mark.parametrize("near", [False, True])
def test_render_native_matches_numpy(near):
    V, F = wavy_mesh(20)
    M = len(F)
    uv = np.random.default_rng(2).uniform(0, 1, (M, 3, 2)).astype(np.float32)
    page = (np.arange(M) % 3 - 1).astype(np.int32)  # -1: untextured
    pages = [np.full((16, 16, 3), 40 * (k + 1), np.uint8) for k in range(2)]
    pages[1][::2] = 250
    vp = Viewpoint(np.array([5.0, 5.0, 0.0]), 3.0 if near else 18.0, 30.0, 35.0)
    args = (V, F, uv, page, pages, None, vp.center, vp.rotation(), vp.focal(120), 80.0, 60.0, 0.5, (0, 0, 0), 160, 120)
    rgb0, d0, f0 = npk.render_mesh(*args)
    rgb1, d1, f1 = accel.render_mesh(*args)
    same = f0 == f1
    assert same.mean() > 0.995 and (f1 >= 0).mean() > 0.1
    assert np.abs(rgb0[same].astype(int) - rgb1[same]).max() <= 2
    assert np.allclose(d0[same & (f0 >= 0)], d1[same & (f0 >= 0)], rtol=1e-5)


def test_viewpoint_ray_and_project_agree(town):
    _, index, corners = town
    vp = Viewpoint.fit(index, yaw=35, pitch=50)
    xy, z = vp.project(corners[0], 640, 480)
    o, d = vp.ray(*xy[0], 640, 480)
    assert np.allclose(o + d * np.linalg.norm(corners[0][0] - o), corners[0][0], atol=1e-6)
    rgb, depth, face = render_view(index, vp, 320, 240)
    assert rgb.shape == (240, 320, 3) and (face >= 0).mean() > 0.15
    # the rendered depth under a pixel is where the view ray meets the mesh
    r, c = 120, 160
    o, d = vp.ray(c + 0.5, r + 0.5, 320, 240)
    _, _, t = index.raycast(o, d)
    fwd = vp.rotation()[2]
    assert depth[r, c] == pytest.approx(t[0] * (d @ fwd), rel=1e-3)
    vp.orbit(10, 5)
    vp.pan(20, 0, 320, 240)
    vp.zoom(0.5, toward=corners[0][0])
    assert vp.distance > 0


# ---------------------------------------------------------------------------------------------
# snapping


def test_feature_edges_and_corner_snap(town):
    _, index, corners = town
    mask, corner = feature_edges(index.vertices, index.faces, 30.0)
    found = index.corners()
    for roof in corners:
        for p in roof:
            assert np.linalg.norm(found - p, axis=1).min() < 1e-9
    p = corners[1][2] + [0.2, -0.15, 0.1]
    s = index.snap(p, 0.5)
    assert s.kind == "corner" and np.allclose(s.point, corners[1][2])
    # mid-way along a roof edge, off the corners
    mid = 0.5 * (corners[1][0] + corners[1][1]) + [0, 0.05, 0.05]
    s = index.snap(mid, 0.3)
    assert s.kind == "mesh_edge" and abs(s.point[1] - corners[1][0][1]) < 1e-9
    # a drawn vertex wins over the mesh
    drawn = [(np.array([p + [0.05, 0, 0]]), False)]
    assert index.snap(p, 0.5, drawn).kind == "vertex"
    assert index.snap(corners[0][0] + [0, 0, 50], 0.5).kind == "surface"


def test_crop_by_window_and_polygon(town):
    _, index, corners = town
    lo = OFFSET + [-10, -10, -100]
    hi = OFFSET + [10, 10, 100]
    sub = index.crop((lo[0], lo[1], hi[0], hi[1]))
    assert 0 < sub.n_faces < index.n_faces
    cen = sub.vertices[sub.faces].mean(axis=1) + OFFSET
    assert (np.abs(cen[:, :2] - OFFSET[:2]) <= 10).all()
    poly = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [lo[0], hi[1]]])
    assert 0 < index.crop(poly).n_faces < sub.n_faces


# ---------------------------------------------------------------------------------------------
# photos: the corner drawn in a photo against the true corner


def test_pick_in_photo_hits_true_point(town):
    _, index, corners = town
    rays = PhotoRays(oblique_recon(index), index)
    errs = []
    for roof in corners:
        centre = roof.mean(axis=0)
        for p in roof:
            q = p + 0.3 * (centre - p) / np.linalg.norm(centre - p)  # 30 cm inside the roof
            best = rays.views(q)[0]
            u, v = np.round(np.array([best.u, best.v]) * 2) / 2  # a click lands on half pixels
            pick = rays.pick(best.name, u, v)
            errs.append(np.linalg.norm(pick.point - q))
    errs = np.array(errs)
    assert np.median(errs) < 0.02 and errs.max() < 0.05


def test_corner_from_photo_with_snap(town):
    _, index, corners = town
    rays = PhotoRays(oblique_recon(index), index)
    rng = np.random.default_rng(5)
    corner_list = index.corners()
    for roof in corners:
        for p in roof:
            views = rays.views(p)
            assert views and views[0].visible
            u, v = np.array([views[0].u, views[0].v]) + rng.uniform(-3, 3, 2)
            pick = rays.pick(views[0].name, u, v, snap_px=8, corners=corner_list)
            assert pick.kind == "corner"
            assert np.linalg.norm(pick.point - p) < 1e-6


def test_views_marks_hidden_photos(town):
    _, index, corners = town
    rays = PhotoRays(oblique_recon(index), index)
    # the foot of a wall is hidden from the photo looking at the far side of the building
    roof = corners[0]
    all_views = rays.views(roof[0], hidden=True)
    assert len(all_views) >= 3
    seen = [w.visible for w in all_views]
    assert seen == sorted(seen, reverse=True)
    names = {w.name for w in rays.views(roof[0])}
    assert names <= {w.name for w in all_views}
    out = rays.views(roof[0])[0].to_dict()
    assert {"image", "u", "v", "visible", "distance_m", "angle_deg"} <= set(out)
    # a point inside a building is hidden from every photo
    inside = roof.mean(axis=0) - [0, 0, 1.0]
    assert rays.views(inside) == []
    assert all(not w.visible for w in rays.views(inside, hidden=True))


def test_pick_lookup_by_file_name(town):
    _, index, _ = town
    rays = PhotoRays(oblique_recon(index), index)
    assert rays.image_id("IMG_0003.JPG") == 3 and rays.image_id("sub/IMG_0003.JPG") == 3
    with pytest.raises(KeyError):
        rays.image_id("nope.jpg")
    assert rays.pick(1, 2000, 1500) is not None
    assert rays.pick(2, 2000, 5) is None or rays.pick(2, 2000, 5).distance > 0


# ---------------------------------------------------------------------------------------------
# textured OBJ round trip


def test_read_textured_obj_and_render(tmp_path):
    V, F = wavy_mesh(10)
    M = len(F)
    uv = np.random.default_rng(3).uniform(0, 1, (M, 3, 2)).astype(np.float32)
    page = (np.arange(M) % 2).astype(np.int32)
    pages = [np.full((8, 8, 3), 60, np.uint8), np.full((8, 8, 3), 200, np.uint8)]
    write_obj(tmp_path / "mesh.obj", Mesh(V, F), Texture(uv, page, pages), offset=(E0, N0, 10.0))
    mesh, uv2, page2, files = read_textured_obj(tmp_path / "mesh.obj")
    assert mesh.n_faces == M and len(files) == 2 and uv2.shape == (M, 3, 2)
    index = MeshIndex.load(tmp_path / "mesh.obj")
    assert np.allclose(index.offset, [E0, N0, 10.0])
    lo, hi = index.bounds
    assert lo[0] == pytest.approx(E0) and hi[2] == pytest.approx(11.0, abs=0.01)
    # the same face keeps its page and colour through the file
    rgb, _, face = render_view(index, Viewpoint.fit(index, pitch=80), 120, 90)
    hit = face >= 0
    want = np.where(index.page[face[hit]] == 0, 60, 200)
    assert np.mean(np.abs(rgb[hit][:, 0].astype(int) - want) <= 2) > 0.97


# ---------------------------------------------------------------------------------------------
# building tools


def test_right_angle_and_parallel_locks():
    p = lock_right_angle([0, 0, 1], [10, 0, 1], [11, 5, 3])
    assert np.allclose(p[:2], [10, 5.0990195], atol=1e-6) or abs(np.dot([p[0] - 10, p[1]], [-10, 0])) < 1e-9
    assert p[2] == 3
    q = lock_parallel([0, 5, 0], [7, 6, 2], [1, 0, 0])
    assert np.allclose(q, [7, 5, 2])


def test_rectangles():
    r = rectangle([0, 0, 2], [10, 0, 2], 4)
    assert np.allclose(r[:, :2], [[0, 0], [10, 0], [10, 4], [0, 4]])
    r = rectangle_through([0, 0, 0], [10, 0, 0], [3, -6, 0])
    assert np.allclose(r[:, :2], [[0, 0], [10, 0], [10, -6], [0, -6]])


def test_square_and_shared_walls():
    rng = np.random.default_rng(0)
    th = np.radians(20)
    Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    ring = (np.array([[0, 0], [12, 0], [12, 8], [0, 8]]) @ Rm.T) + rng.normal(0, 0.15, (4, 2))
    sq = square(np.c_[ring, np.full(4, 5.0)])
    for k in range(4):
        a, b, c = sq[k - 1, :2], sq[k, :2], sq[(k + 1) % 4, :2]
        cosang = np.dot(a - b, c - b) / np.linalg.norm(a - b) / np.linalg.norm(c - b)
        assert abs(cosang) < 1e-9
    assert np.allclose(sq[:, 2], 5.0)
    neighbour = np.array([[12.1, 0.1, 5], [20, 0, 5], [20, 8, 5], [12.05, 7.9, 5]])
    mine = np.array([[0, 0, 5], [12, 0, 5], [12, 8, 5], [0, 8, 5.0]])
    out = share_walls(mine, [neighbour], 0.3)
    assert np.allclose(out[1, :2], [12.1, 0.1]) and np.allclose(out[2, :2], [12.05, 7.9])
    assert np.allclose(out[0], mine[0])


def plane_surface():
    """A height model z = 100 + 0.1 x over 0..20 m, 0.5 m cells."""
    spec = GridSpec(x_left=-1.0, y_top=11.0, res=0.5, ncols=44, nrows=24)
    x = spec.x_left + (np.arange(spec.ncols) + 0.5) * spec.res
    grid = np.tile((100 + 0.1 * x).astype(np.float32), (spec.nrows, 1))
    return HeightSurface(grid, spec, 0.0, "DTM")


def test_heights_from_surface():
    v = set_heights([[0, 0, 0], [10, 0, 0]], plane_surface())
    assert np.allclose(v[:, 2], [100, 101], atol=1e-4)
    f = footprint([[0, 0, 50], [10, 0, 50], [10, 5, 50]], plane_surface())
    assert np.allclose(f[:, 2], [100, 101, 101], atol=1e-4)


# ---------------------------------------------------------------------------------------------
# cadastre layers


@pytest.mark.parametrize("lang,building", [("en", "BUILDING"), ("tr", "BINA")])
def test_cadastre_template_and_export(tmp_path, lang, building):
    store = VectorStore(tmp_path / "vectors" / "layers.json", "EPSG:32635")
    added = add_template(store, lang)
    assert building in added and add_template(store, lang) == []
    ring = [[E0, N0, 12.5], [E0 + 10, N0, 12.5], [E0 + 10, N0 + 6, 12.5], [E0, N0 + 6, 12.5]]
    store.add_feature(building, [ring], {"floors" if lang == "en" else "kat": 3})
    out = store.export(tmp_path / "cad.dxf", [building])
    text = out.read_text(errors="ignore")
    assert building in text
    gp = store.export(tmp_path / "cad.gpkg", [building])
    from topolux.vector.gpkg import read_gpkg

    layers = read_gpkg(gp)
    f = layers[0].features[0]
    assert np.allclose(np.asarray(f.parts[0])[:, 2], 12.5)
    json.loads((tmp_path / "vectors" / "layers.json").read_text())

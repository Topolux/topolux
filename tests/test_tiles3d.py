"""glTF binary files and 3D Tiles: what is written reads back, in the right place on the Earth."""

import io
import json

import numpy as np
import pytest

pytest.importorskip("pyproj")

from PIL import Image  # noqa: E402
from topolux.export import tiles3d  # noqa: E402
from topolux.export.gltf import (  # noqa: E402
    POINTS,
    GlbWriter,
    accessor_array,
    from_y_up,
    mesh_primitives,
    read_glb,
    to_y_up,
    weld_corners,
)
from topolux.georef import crs as crsmod  # noqa: E402

CRS = "EPSG:32635"
OFFSET = np.array([500_000.0, 4_500_000.0, 100.0])


def tile_parts(tileset_dir, uri, transform, crs=CRS):
    """Each primitive of a tile: (true coordinates in ``crs``, indices or None, primitive, doc, binary)."""
    doc, binary = read_glb(tileset_dir / uri)
    m = np.array(transform, np.float64).reshape(4, 4).T
    out = []
    for node in doc["nodes"]:
        t = np.array(node.get("translation", [0.0, 0.0, 0.0]))
        for prim in doc["meshes"][node["mesh"]]["primitives"]:
            p = accessor_array(doc, binary, prim["attributes"]["POSITION"]).astype(np.float64) + t
            enu = from_y_up(p)
            ecef = enu @ m[:3, :3].T + m[:3, 3]
            llh = crsmod.ecef_to_geodetic(ecef)
            xyz = crsmod.transform(llh, tiles3d.GEOGRAPHIC_3D, crs)
            idx = accessor_array(doc, binary, prim["indices"]).reshape(-1, 3) if "indices" in prim else None
            out.append((xyz, idx, prim, doc, binary))
    return out


def walk(node, depth=0):
    yield node, depth
    for c in node.get("children", []):
        yield from walk(c, depth + 1)


def texture_of(doc, binary, prim) -> np.ndarray:
    tex = doc["materials"][prim["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    view = doc["bufferViews"][doc["images"][doc["textures"][tex]["source"]]["bufferView"]]
    start = view.get("byteOffset", 0)
    return np.asarray(Image.open(io.BytesIO(binary[start:start + view["byteLength"]])).convert("RGB"))


def sample(img, uv_down):
    h, w = img.shape[:2]
    x = np.clip((uv_down[:, 0] * w).astype(int), 0, w - 1)
    y = np.clip((uv_down[:, 1] * h).astype(int), 0, h - 1)
    return img[y, x].astype(float)


# -- glTF ------------------------------------------------------------------------------------------

def test_glb_reads_back():
    rng = np.random.default_rng(1)
    gw = GlbWriter({"crs": CRS})
    V = rng.normal(size=(50, 3)).astype(np.float32)
    F = rng.integers(0, 50, size=(40, 3))
    col = rng.integers(0, 256, size=(50, 3)).astype(np.uint8)
    prims = mesh_primitives(gw, V, F, colors=col)
    gw.mesh(prims, translation=[1.0, 2.0, 3.0])
    pts = rng.normal(size=(7, 3)).astype(np.float32)
    cls = np.array([1, 2, 2, 6, 6, 6, 9], np.uint8)
    gw.mesh([gw.primitive(pts, mode=POINTS, colors=col[:7], material=gw.material(), extra={"_CLASSIFICATION": cls})])
    doc, binary = read_glb(gw.to_bytes())
    assert doc["asset"]["version"] == "2.0" and doc["asset"]["extras"]["crs"] == CRS
    assert doc["nodes"][0]["translation"] == [1.0, 2.0, 3.0]
    p0 = doc["meshes"][0]["primitives"][0]
    got = accessor_array(doc, binary, p0["attributes"]["POSITION"])
    idx = accessor_array(doc, binary, p0["indices"]).reshape(-1, 3)
    assert np.allclose(got[idx], V[F])
    assert np.array_equal(accessor_array(doc, binary, p0["attributes"]["COLOR_0"])[idx], col[F])
    p1 = doc["meshes"][1]["primitives"][0]
    assert p1["mode"] == POINTS
    assert np.array_equal(accessor_array(doc, binary, p1["attributes"]["_CLASSIFICATION"]), cls)
    assert np.allclose(accessor_array(doc, binary, p1["attributes"]["POSITION"]), pts)
    assert np.allclose(from_y_up(to_y_up(V)), V)


def test_weld_corners_splits_vertices_at_texture_seams():
    faces = np.array([[0, 1, 2], [2, 1, 3]])
    uv = np.array([[[0, 0], [1, 0], [0, 1]], [[0, 1], [1, 0], [1, 1]]], np.float32)
    src, f, nuv = weld_corners(faces, uv)
    assert len(src) == 4 and np.array_equal(src[f], faces) and np.allclose(nuv[f], uv)
    uv[1, 0] = [0.5, 0.5]  # vertex 2 now sits at two places of the texture
    src, f, nuv = weld_corners(faces, uv)
    assert len(src) == 5 and np.array_equal(src[f], faces) and np.allclose(nuv[f], uv)


def test_read_obj_textured(tmp_path):
    from topolux.mesh.mesh import Mesh, Texture, read_obj_textured, write_obj

    mesh, uv, page, pages = grid_mesh(12)
    write_obj(tmp_path / "m.obj", mesh, Texture(uv, page, pages), offset=OFFSET, image_format="png")
    got, guv, gpage, files = read_obj_textured(tmp_path / "m.obj")
    assert [f.name for f in files] == ["m_texture_0.png", "m_texture_1.png"]
    assert np.allclose(got.vertices, mesh.vertices, atol=1e-4)
    order = np.argsort(page, kind="stable")  # faces come back grouped by page
    assert np.array_equal(got.faces, mesh.faces[order]) and np.array_equal(gpage, page[order])
    assert np.allclose(guv, uv[order], atol=1e-6)
    col = Mesh(mesh.vertices, mesh.faces, np.full((mesh.n_vertices, 3), 200, np.uint8))
    write_obj(tmp_path / "c.obj", col)
    got, guv, gpage, files = read_obj_textured(tmp_path / "c.obj")
    assert guv is None and gpage is None and not files and np.array_equal(got.colors, col.colors)


# -- mesh tiles ------------------------------------------------------------------------------------

CELL = 16
PAGE = 1024


def grid_mesh(n, step=1.25):
    """A terrain grid; every quad has its own piece of a two-page atlas, at a shuffled place."""
    from topolux.mesh.mesh import Mesh

    x, y = np.meshgrid(np.arange(n) * step, np.arange(n) * step)
    z = 3.0 * np.sin(x / 17.0) + 2.0 * np.cos(y / 11.0)
    V = np.c_[x.ravel(), y.ravel(), z.ravel()]
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1))
    a = (j * n + i).ravel()
    F = np.concatenate([np.c_[a, a + 1, a + n + 1], np.c_[a, a + n + 1, a + n]])
    q = len(a)
    per_page = (PAGE // CELL) ** 2
    cell = np.random.default_rng(3).permutation(2 * per_page)[:q]
    page = np.concatenate([cell // per_page] * 2).astype(np.int32)
    k = cell % per_page
    cx = (k % (PAGE // CELL)) * CELL
    cy = (k // (PAGE // CELL)) * CELL
    lo, hi = 2.0, CELL - 2.0
    c00 = np.c_[cx + lo, cy + hi]  # pixel corners of the quad's piece (y down), quad corner (0, 0) at the bottom
    c10 = np.c_[cx + hi, cy + hi]
    c11 = np.c_[cx + hi, cy + lo]
    c01 = np.c_[cx + lo, cy + lo]
    px = np.concatenate([np.stack([c00, c10, c11], 1), np.stack([c00, c11, c01], 1)])
    uv = np.stack([px[..., 0] / PAGE, 1.0 - px[..., 1] / PAGE], axis=2).astype(np.float32)
    yy, xx = np.mgrid[0:PAGE, 0:PAGE]
    pages = [np.stack([xx * 255 // PAGE, yy * 255 // PAGE, np.full_like(xx, 60 + 120 * p)], 2).astype(np.uint8)
             for p in range(2)]
    return Mesh(V, F.astype(np.int32)), uv, page, pages


@pytest.fixture(scope="module")
def mesh_tiles(tmp_path_factory):
    from topolux.mesh.mesh import Texture, write_obj

    tmp = tmp_path_factory.mktemp("meshtiles")
    mesh, uv, page, pages = grid_mesh(80)
    files = write_obj(tmp / "m.obj", mesh, Texture(uv, page, pages), image_format="png")
    page_files = [f for f in files if f.suffix == ".png"]
    center = (mesh.vertices.min(0) + mesh.vertices.max(0)) / 2
    frame = tiles3d.EarthFrame(CRS, OFFSET, center)
    summary = tiles3d.mesh_tileset(tmp / "tiles", mesh.vertices, mesh.faces, frame, uv, page, page_files,
                                   faces_per_tile=1000, page_size=512, quality=95)
    ts = json.loads((tmp / "tiles" / "tileset.json").read_text())
    return tmp / "tiles", ts, summary, mesh, uv, page, pages


def test_mesh_tileset_structure(mesh_tiles):
    out, ts, summary, mesh, *_ = mesh_tiles
    root = ts["root"]
    assert ts["asset"]["version"] == "1.1" and root["refine"] == "REPLACE" and len(root["transform"]) == 16
    assert summary["faces"] == mesh.n_faces and summary["levels"] >= 4
    nodes = list(walk(root))
    assert len(nodes) == summary["tiles"]
    for node, _ in nodes:
        assert (out / node["content"]["uri"]).exists()
        kids = node.get("children", [])
        if kids:
            assert node["geometricError"] > max(k["geometricError"] for k in kids)
        else:
            assert node["geometricError"] == 0
    assert ts["geometricError"] > root["geometricError"]


def test_mesh_tiles_in_place_and_complete(mesh_tiles):
    out, ts, summary, mesh, uv, page, pages = mesh_tiles
    root = ts["root"]
    step = 1.25
    n = 80
    seen = np.zeros(mesh.n_faces, int)
    tex_err = []
    for node, _ in walk(root):
        if node.get("children"):
            continue
        for xyz, idx, prim, doc, binary in tile_parts(out, node["content"]["uri"], root["transform"]):
            local = xyz - OFFSET
            # every vertex back on the grid, within a millimetre
            gx, gy = local[:, 0] / step, local[:, 1] / step
            assert np.abs(gx - np.round(gx)).max() * step < 1e-3 and np.abs(gy - np.round(gy)).max() * step < 1e-3
            height = 3.0 * np.sin(local[:, 0] / 17.0) + 2.0 * np.cos(local[:, 1] / 11.0)
            assert np.abs(local[:, 2] - height).max() < 1e-3
            c = local[idx].mean(axis=1)
            i, j = np.floor(c[:, 0] / step).astype(int), np.floor(c[:, 1] / step).astype(int)
            fx, fy = c[:, 0] / step - i, c[:, 1] / step - j
            f = j * (n - 1) + i + np.where(fx > fy, 0, (n - 1) ** 2)
            np.add.at(seen, f, 1)
            new = sample(texture_of(doc, binary, prim), accessor_array(doc, binary, prim["attributes"]["TEXCOORD_0"])
                         [idx].mean(axis=1))
            ouv = uv[f].mean(axis=1)
            orig = np.empty_like(new)
            for p in (0, 1):
                on = page[f] == p
                orig[on] = sample(pages[p], np.c_[ouv[on, 0], 1 - ouv[on, 1]])
            tex_err.append(np.abs(new - orig).max(axis=1))
    assert np.array_equal(seen, np.ones(mesh.n_faces, int))  # the leaves hold every face once
    tex_err = np.concatenate(tex_err)
    assert np.median(tex_err) <= 3 and np.percentile(tex_err, 99) <= 12


def test_mesh_parent_tiles_are_simpler(mesh_tiles):
    out, ts, *_ = mesh_tiles
    root = ts["root"]

    def faces(node):
        return sum(len(idx) for _, idx, *_ in tile_parts(out, node["content"]["uri"], root["transform"]))

    def below(node):
        kids = node.get("children", [])
        return sum(below(k) for k in kids) if kids else faces(node)

    for node, _ in walk(root):
        if node.get("children"):
            assert faces(node) < 0.7 * below(node)
    parts = tile_parts(out, root["content"]["uri"], root["transform"])
    assert len(parts) == 1  # a simplified tile gets one texture page
    img = texture_of(parts[0][3], parts[0][4], parts[0][2])
    assert max(img.shape[:2]) <= 512


def test_mesh_tiles_with_vertex_colours(tmp_path):
    mesh, *_ = grid_mesh(30)
    colors = np.random.default_rng(0).integers(0, 256, (mesh.n_vertices, 3)).astype(np.uint8)
    frame = tiles3d.EarthFrame(CRS, OFFSET, mesh.vertices.mean(axis=0))
    tiles3d.mesh_tileset(tmp_path, mesh.vertices, mesh.faces, frame, colors=colors, faces_per_tile=300)
    ts = json.loads((tmp_path / "tileset.json").read_text())
    leaf = next(n for n, _ in walk(ts["root"]) if not n.get("children"))
    xyz, idx, prim, doc, binary = tile_parts(tmp_path, leaf["content"]["uri"], ts["root"]["transform"])[0]
    got = accessor_array(doc, binary, prim["attributes"]["COLOR_0"])
    local = xyz - OFFSET
    k = np.round(local[:, 1] / 1.25).astype(int) * 30 + np.round(local[:, 0] / 1.25).astype(int)
    assert np.array_equal(got, colors[k])


def test_coordinate_systems():
    assert tiles3d.usable(CRS) and tiles3d.usable(crsmod.local_enu_crs(41.0, 29.0, 50.0))
    assert not tiles3d.usable(None) and not tiles3d.usable("")


# -- point cloud tiles -----------------------------------------------------------------------------

def test_cloud_tileset_holds_every_point_once(tmp_path):
    from topolux.io.cloudsource import PointSource
    from topolux.io.pointcloud import write_las

    rng = np.random.default_rng(5)
    n = 150_000
    xyz = np.c_[rng.uniform(0, 120, n), rng.uniform(0, 80, n), rng.uniform(0, 15, n)]
    rgb = rng.integers(0, 256, (n, 3)).astype(np.uint8)
    cls = rng.choice(np.array([1, 2, 6], np.uint8), n)
    write_las(tmp_path / "c.las", xyz, rgb, offset=OFFSET, classification=cls)
    truth = np.round((xyz + OFFSET) * 1000).astype(np.int64)  # the LAS file stores millimetres
    summary = tiles3d.cloud_tileset(tmp_path / "tiles", PointSource.open(tmp_path / "c.las"), CRS, tmp_path)
    assert summary["points"] == n and summary["tiles"] > 1
    assert not (tmp_path / "octree").exists()
    ts = json.loads((tmp_path / "tiles" / "tileset.json").read_text())
    assert ts["root"]["refine"] == "ADD"
    got, got_rgb, got_cls = [], [], []
    for node, _ in walk(ts["root"]):
        if "content" not in node:
            continue
        for p, _, prim, doc, binary in tile_parts(tmp_path / "tiles", node["content"]["uri"], ts["root"]["transform"]):
            assert prim["mode"] == POINTS
            got.append(p)
            got_rgb.append(accessor_array(doc, binary, prim["attributes"]["COLOR_0"]))
            got_cls.append(accessor_array(doc, binary, prim["attributes"]["_CLASSIFICATION"]))
    got = np.concatenate(got)
    assert len(got) == n
    a = np.lexsort(truth.T)
    b = np.lexsort(np.round(got * 1000).astype(np.int64).T)
    assert np.abs(got[b] * 1000 - truth[a]).max() < 2.0  # within 2 mm of where they were
    assert np.array_equal(np.concatenate(got_rgb)[b], rgb[a])
    assert np.array_equal(np.concatenate(got_cls)[b], cls[a])


def test_tiles_command(tmp_path, capsys):
    from topolux.cli import main
    from topolux.io.pointcloud import write_las
    from topolux.mesh.mesh import Texture, write_obj

    mesh, uv, page, pages = grid_mesh(20)
    write_obj(tmp_path / "m.obj", mesh, Texture(uv, page, pages), offset=OFFSET)
    write_las(tmp_path / "c.las", mesh.vertices, offset=OFFSET)
    assert main(["tiles", "--mesh", str(tmp_path / "m.obj"), "--cloud", str(tmp_path / "c.las"), "--crs", CRS,
                 "--out", str(tmp_path / "web"), "-q"]) == 0
    assert "mesh tiles" in capsys.readouterr().out
    for f in ("mesh.glb", "mesh/tileset.json", "cloud/tileset.json"):
        assert (tmp_path / "web" / f).is_file()
    doc, _ = read_glb(tmp_path / "web" / "mesh.glb")
    center = (mesh.vertices.min(0) + mesh.vertices.max(0)) / 2
    assert np.allclose(doc["asset"]["extras"]["origin"], OFFSET + center, atol=1e-3)
    # without a coordinate system only the GLB file
    assert main(["tiles", "--mesh", str(tmp_path / "m.obj"), "--out", str(tmp_path / "plain"), "-q"]) == 0
    assert (tmp_path / "plain" / "mesh.glb").is_file() and not (tmp_path / "plain" / "mesh").exists()


@pytest.mark.parametrize("simplified", [False, True])
def test_repacked_texture_keeps_colours(tmp_path, simplified):
    # a smooth colour ramp on two source pages; small separate triangles spread over them
    yy, xx = np.mgrid[0:600, 0:800]
    files = []
    for p in range(2):
        img = np.stack([xx * 255 // 800, yy * 255 // 600, np.full_like(xx, 80 + 100 * p)], -1).astype(np.uint8)
        files.append(tmp_path / f"page{p}.png")
        Image.fromarray(img).save(files[-1])
    rng = np.random.default_rng(1)
    n = 60
    corner = rng.uniform([40, 40], [700, 500], (n, 2))
    px = np.stack([corner, corner + [30, 0], corner + [0, 30]], 1)
    page = np.arange(n) % 2
    uv = np.stack([px[..., 0] / 800, 1 - px[..., 1] / 600], -1)
    faces = np.arange(3 * n).reshape(n, 3)
    new_uv, new_page, enc = tiles3d.repack_texture(faces, uv, page, tiles3d.PageSource(files), 1024,
                                                   simplified, 95)
    canvases = [np.asarray(Image.open(io.BytesIO(e[0])).convert("RGB")).astype(int) for e in enc]
    errs = []
    for f in range(n):
        c = canvases[new_page[f]]
        u, v = new_uv[f].mean(0)
        got = c[int(v * c.shape[0]), int(u * c.shape[1])]
        sx, sy = px[f].mean(0)
        want = np.array([sx * 255 // 800, sy * 255 // 600, 80 + 100 * page[f]])
        errs.append(np.abs(got - want).max())
    assert np.max(errs) <= 6

"""Semi-automatic building extraction on a synthetic town with eaved buildings and a tree."""

import json
import math
from collections import Counter

import numpy as np
import pytest
from topolux import accel
from topolux.accel import _numpy as npk
from topolux.extract import CandidateStore, find, find_footprints, model, write
from topolux.extract import geometry as geo
from topolux.raster.grid import GridSpec
from topolux.raster.volume import HeightSurface

# ---------------------------------------------------------------------------------------------
# the town: a gable, a hip and a flat roof, each with 0.6 m eaves, facade points under the eaves
# (as from oblique photos), a tree and gently sloping ground

G0 = 100.0
def ground(x, y):
    return G0 + 0.01 * x + 0.005 * y

BUILDINGS = [  # name, centre, L, W, angle deg, wall height, slope, roof, overhang
    ("gable", (20.0, 20.0), 14.0, 9.0, 20.0, 6.0, 0.6, "gable", 0.6),
    ("hip", (50.0, 22.0), 11.0, 10.0, -10.0, 5.0, 0.5, "hip", 0.6),
    ("flat", (30.0, 52.0), 16.0, 10.0, 35.0, 7.0, 0.0, "flat", 0.6),
]

def local(b, x, y):
    _, (cx, cy), L, W, ang, *_ = b
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    dx, dy = x - cx, y - cy
    return c * dx + s * dy, -s * dx + c * dy

def world(b, u, v):
    _, (cx, cy), L, W, ang, *_ = b
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    return cx + c * u - s * v, cy + s * u + c * v

def gz(b):  # building ground: lowest ground at the corners
    return min(ground(*world(b, su * b[2] / 2, sv * b[3] / 2)) for su in (-1, 1) for sv in (-1, 1))

def roof(b, u, v):
    name, _, L, W, ang, H, s, kind, o = b
    base = gz(b) + H
    if kind == "gable":
        return base + s * (W / 2 - np.abs(v))
    if kind == "hip":
        return base + s * np.minimum(W / 2 - np.abs(v), L / 2 - np.abs(u))
    return base + 0 * u

def truth(b):
    L, W = b[2], b[3]
    return np.array([world(b, su * L / 2, sv * W / 2) for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))])

def make(res=0.1, spacing=0.2, noise=0.02, seed=1, facades=True):
    rng = np.random.default_rng(seed)
    spec = GridSpec(0.0, 75.0, res, int(75 / res), int(75 / res))
    xs, ys = spec.cell_centers()
    X, Y = np.meshgrid(xs, ys)
    dtm = ground(X, Y)
    dsm = dtm.copy()
    pts, cls = [], []
    gx, gy = np.meshgrid(np.arange(0, 75, 0.5), np.arange(0, 75, 0.5))
    gx, gy = gx.ravel(), gy.ravel()
    for b in BUILDINGS:
        L, W, o = b[2], b[3], b[8]
        u, v = local(b, X, Y)
        inside = (np.abs(u) <= L / 2 + o) & (np.abs(v) <= W / 2 + o)
        dsm[inside] = roof(b, u[inside], v[inside])
        # roof points
        uu, vv = np.meshgrid(np.arange(-L / 2 - o, L / 2 + o, spacing), np.arange(-W / 2 - o, W / 2 + o, spacing))
        uu, vv = uu.ravel(), vv.ravel()
        wx, wy = world(b, uu, vv)
        pts.append(np.c_[wx, wy, roof(b, uu, vv)])
        cls.append(np.full(len(uu), 6))
        gu, gv = local(b, gx, gy)
        keep = ~((np.abs(gu) <= L / 2 + o) & (np.abs(gv) <= W / 2 + o))
        gx, gy = gx[keep], gy[keep]
        if facades:  # wall points below the eaves
            g = gz(b)
            for su, sv, along, length in ((0, -1, "u", L), (0, 1, "u", L), (-1, 0, "v", W), (1, 0, "v", W)):
                t = np.arange(-length / 2, length / 2, spacing)
                for t0 in t:
                    uw = su * L / 2 if along == "v" else t0
                    vw = sv * W / 2 if along == "u" else t0
                    top = float(roof(b, np.array(uw), np.array(vw)))
                    if b[7] != "flat":
                        top = min(top, g + b[5] - b[6] * o)  # under the eaves
                    hz = np.arange(g + 0.2, top - 0.3, spacing)
                    wx, wy = world(b, uw, vw)
                    pts.append(np.c_[np.full(len(hz), wx), np.full(len(hz), wy), hz])
                    cls.append(np.full(len(hz), 6))
    # a tree
    tx, ty, tr = 60.0, 55.0, 4.0
    d = np.hypot(X - tx, Y - ty)
    crown = d < tr
    dsm[crown] = np.maximum(dsm[crown], ground(X[crown], Y[crown]) + 6 + 2 * np.sqrt(1 - (d[crown] / tr) ** 2)
                            + rng.normal(0, 0.5, crown.sum()))
    n = 4000
    ang, rad = rng.uniform(0, 2 * np.pi, n), tr * np.sqrt(rng.uniform(0, 1, n))
    px, py = tx + rad * np.cos(ang), ty + rad * np.sin(ang)
    pts.append(np.c_[px, py, ground(px, py) + 4 + rng.uniform(0, 4, n)])
    cls.append(np.full(n, 5))
    pts.append(np.c_[gx, gy, ground(gx, gy)])
    cls.append(np.full(len(gx), 2))
    P = np.concatenate(pts)
    P += rng.normal(0, noise, P.shape)
    C = np.concatenate(cls).astype(np.uint8)
    dsm = dsm + rng.normal(0, noise, dsm.shape)
    zoff = 100.0
    return (HeightSurface((dsm - zoff).astype(np.float32), spec, zoff, "DSM"),
            HeightSurface((dtm - zoff).astype(np.float32), spec, zoff, "DTM"), P, C)


@pytest.fixture(scope="module")
def town():
    return make()


def corner_error(ring, true):
    """Largest distance from a true corner to the nearest found corner (m)."""
    return max(float(np.min(np.hypot(*(np.asarray(ring)[:, :2] - p).T))) for p in true)


def match(items, b, ring=lambda c: c.ring):
    tr = truth(b)
    best = max(items, key=lambda c: geo.polygon_iou(ring(c), tr, 0.05))
    return best if geo.polygon_iou(ring(best), tr, 0.05) > 0.5 else None


def closed(faces) -> bool:
    edges = Counter()
    for _, r in faces:
        r = [tuple(p) for p in np.round(r, 6)]
        for i in range(len(r)):
            edges[(r[i], r[(i + 1) % len(r)])] += 1
    return all(edges.get((b, a), 0) == c for (a, b), c in edges.items())


def volume(faces) -> float:
    v = 0.0
    for _, r in faces:
        for t in geo.triangulate(r):
            v += np.linalg.det(r[list(t)]) / 6.0
    return v


# ---------------------------------------------------------------------------------------------
# kernels and geometry


def test_segment_planes_native_matches_numpy():
    rng = np.random.default_rng(1)
    x, y = rng.uniform(0, 10, 4000), rng.uniform(0, 8, 4000)
    roof = np.c_[x, y, 6 + math.tan(math.radians(30)) * (4 - np.abs(y - 4))]
    xw, zw = rng.uniform(0, 10, 1500), rng.uniform(0, 5.5, 1500)
    walls = [np.c_[xw, np.full_like(xw, yy), zw] for yy in (0.5, 7.5)]
    P = np.vstack([roof] + walls)
    P += rng.normal(0, 0.01, P.shape)
    P -= P.mean(axis=0)
    a = accel.segment_planes(P, 0.5, math.radians(10), 0.08, 50)
    b = npk.segment_planes(P, 0.5, math.radians(10), 0.08, 50)
    assert np.array_equal(a[0], b[0])
    assert np.allclose(a[1], b[1], rtol=0, atol=1e-9)
    assert np.allclose(a[3], b[3], rtol=0, atol=1e-9)
    assert len(a[1]) == 4  # two roof faces, two walls
    nz = np.sort(np.abs(a[1][:, 2]))
    assert nz[:2] == pytest.approx([0, 0], abs=0.01)
    assert nz[2:] == pytest.approx([math.cos(math.radians(30))] * 2, abs=0.01)
    assert (a[0] >= 0).mean() > 0.9


def test_polygon_helpers():
    sq = np.array([[0, 0], [10, 0], [10, 6], [0, 6.0]])
    noisy = np.array([[0, 0], [5, 0.05], [10, 0], [10.1, 3], [10, 6], [0, 6], [0.05, 3]])
    s = geo.simplify(noisy, 0.2)
    assert len(s) == 4 and geo.polygon_iou(s, sq, 0.05) > 0.98
    skew = np.array([[0, 0], [10, 0.3], [9.8, 6.1], [0.1, 5.9]])
    r = geo.regularize(skew, 15)
    for k in range(len(r)):
        a, b = r[k - 1] - r[k], r[(k + 1) % len(r)] - r[k]
        assert abs(a @ b) < 1e-9 * np.linalg.norm(a) * np.linalg.norm(b)
    half = geo.clip_halfplane(np.c_[sq, np.zeros(4)], 1.0, 0.0, -4.0)  # x <= 4
    assert geo.signed_area(half) == pytest.approx(24.0)
    assert geo.clip_halfplane(sq, 1.0, 0.0, 20.0).size == 0
    ring = geo.ring_from_lines([(0, -1), (11, 0), (0, 7), (-1, 0)], [(1, 0), (0, 1), (-1, 0), (0, -1)])
    assert geo.signed_area(ring) == pytest.approx(12 * 8)
    wall = np.array([[0, 0, 0], [4, 0, 0], [4, 0, 3], [2, 0, 4], [0, 0, 3.0]])
    tris = geo.triangulate(wall)
    assert len(tris) == 3
    for t in tris:
        p = wall[list(t)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        assert n @ geo.newell(wall) > 0


# ---------------------------------------------------------------------------------------------
# footprints, walls, roofs


def test_buildings_found_on_the_walls(town):
    dsm, dtm, P, C = town
    fps = find_footprints(dsm, dtm, points=P, classes=C)
    assert len(fps) == 3  # the tree is left out
    for b in BUILDINGS:
        fp = match(fps, b)
        assert fp is not None, b[0]
        L, W, o = b[2], b[3], b[8]
        # the roof outline includes the eaves
        assert fp.area == pytest.approx((L + 2 * o) * (W + 2 * o), rel=0.02)
        assert corner_error(fp.ring, truth(b)) == pytest.approx(o * math.sqrt(2), abs=0.1)
        m = model(fp, P, dtm)
        assert m.edge_source == ["wall"] * 4
        assert np.array(m.overhang) == pytest.approx([o] * 4, abs=0.05)
        assert corner_error(m.ring, truth(b)) < 0.05
        assert abs(geo.signed_area(m.ring)) == pytest.approx(L * W, rel=0.005)
        assert m.roof_type == b[7] and m.lod == "2.2"
        g = gz(b)
        assert m.ground == pytest.approx(g, abs=0.05)
        ridge = g + b[5] + b[6] * (b[3] / 2)
        assert m.eave == pytest.approx(g + b[5], abs=0.05) and m.ridge == pytest.approx(ridge, abs=0.05)
        assert closed(m.faces)
        kinds = Counter(k for k, _ in m.faces)
        assert kinds["ground"] == 1 and kinds["wall"] == 4
        assert kinds["roof"] == {"gable": 2, "hip": 4, "flat": 1}[b[7]]
        for kind, r in m.faces:
            n = geo.newell(r)
            n /= np.linalg.norm(n)
            if kind == "ground":
                assert n[2] == pytest.approx(-1)
            elif kind == "roof":
                assert n[2] > 0.5
            else:
                out = r[:, :2].mean(axis=0) - m.ring[:, :2].mean(axis=0)
                assert abs(n[2]) < 1e-9 and n[:2] @ out > 0
        # volume of the solid: block to the eaves plus the roof above
        base = L * W * (b[5])
        roof = {"flat": 0.0, "gable": L * W * b[6] * W / 4,
                "hip": b[6] * (W * W * L / 4 - W ** 3 / 12)}[b[7]]
        assert volume(m.faces) == pytest.approx(base + roof, rel=0.01)


def test_roof_outline_without_facades():
    dsm, dtm, P, C = make(facades=False, seed=2)
    cands = find(dsm, dtm, P, C)
    assert len(cands) == 3
    for c in cands:
        assert c.props["wall_edges"] == 0 and c.lod == "2.2"
        assert any("roof outline" in n for n in c.props["notes"])
    flat = match(cands, BUILDINGS[2])
    L, W, o = BUILDINGS[2][2:4] + (BUILDINGS[2][8],)
    assert flat.props["area"] == pytest.approx((L + 2 * o) * (W + 2 * o), rel=0.02)


def test_tree_left_out_by_roughness(town):
    dsm, dtm, _, _ = town
    fps = find_footprints(dsm, dtm)  # no classified cloud
    assert len(fps) == 3
    assert all(match(fps, b) is not None for b in BUILDINGS)
    cands = find(dsm, dtm)  # DSM alone: blocks on the roof outline
    assert {c.lod for c in cands} == {"1.2"} and all(closed(c.faces) for c in cands)


def test_detection_rate_with_noise():
    """Noisier data (5 cm) and a coarser grid still find every building."""
    dsm, dtm, P, C = make(res=0.2, noise=0.05, seed=3)
    cands = find(dsm, dtm, P, C)
    found = [match(cands, b) for b in BUILDINGS]
    assert all(c is not None for c in found)
    for c, b in zip(found, BUILDINGS):
        assert corner_error(c.ring, truth(b)) < 0.15
        assert c.props["area"] == pytest.approx(b[2] * b[3], rel=0.02)


# ---------------------------------------------------------------------------------------------
# candidates and output


def test_candidate_store(tmp_path, town):
    dsm, dtm, P, C = town
    st = CandidateStore(tmp_path / "candidates.json", "EPSG:5254")
    new = st.merge(find(dsm, dtm, P, C))
    assert [c.id for c in new] == [1, 2, 3] and all(c.status == "pending" for c in st)
    again = st.merge(find(dsm, dtm, P, C))  # found again: replaced, same numbers
    assert len(again) == 3 and len(st) == 3 and sorted(c.id for c in st) == [1, 2, 3]
    st.set_status([2], "rejected")
    st.set_status([1], "accepted")
    assert st.merge(find(dsm, dtm, P, C)) == [st.get(3)]  # decided ones are not offered again
    back = CandidateStore(tmp_path / "candidates.json")
    assert back.crs == "EPSG:5254" and [c.status for c in back] == ["accepted", "rejected", "pending"]
    c = back.get(3)
    assert c.faces and np.allclose(c.ring, st.get(3).ring, rtol=0, atol=1e-4)
    assert "LOD2.2" in c.summary()
    with pytest.raises(KeyError):
        back.get(9)


def test_lod2_writers(tmp_path, town):
    dsm, dtm, P, C = town
    cands = find(dsm, dtm, P, C)
    items = [{"id": i + 1, "faces": c.faces, "lod": c.lod, "attributes": {"roof_type": c.roof_type}}
             for i, c in enumerate(cands)]
    nfaces = sum(len(c.faces) for c in cands)
    cj = json.loads(write(tmp_path / "b.json", items, "EPSG:5254").read_text())
    assert cj["type"] == "CityJSON" and cj["version"] == "2.0"
    assert cj["metadata"]["referenceSystem"].endswith("/EPSG/0/5254")
    nv = len(cj["vertices"])
    assert nv == sum(len({tuple(np.round(p, 3)) for _, r in c.faces for p in r}) for c in cands)
    total = 0
    for obj in cj["CityObjects"].values():
        geom = obj["geometry"][0]
        assert obj["type"] == "Building" and geom["type"] == "Solid" and geom["lod"] == "2.2"
        shell = geom["boundaries"][0]
        assert len(shell) == len(geom["semantics"]["values"][0])
        assert all(0 <= i < nv for surf in shell for ring in surf for i in ring)
        types = {s["type"] for s in geom["semantics"]["surfaces"]}
        assert types == {"GroundSurface", "WallSurface", "RoofSurface"}
        total += len(shell)
    assert total == nfaces
    # vertices back in metres
    t, s = np.array(cj["transform"]["translate"]), np.array(cj["transform"]["scale"])
    xyz = np.array(cj["vertices"]) * s + t
    allp = np.concatenate([r for c in cands for _, r in c.faces])
    assert np.abs(xyz.min(axis=0) - allp.min(axis=0)).max() < 1e-3
    obj = write(tmp_path / "b.obj", items).read_text().splitlines()
    assert sum(1 for line in obj if line.startswith("f ")) == nfaces
    assert sum(1 for line in obj if line.startswith("o ")) == 3
    ezdxf = pytest.importorskip("ezdxf")
    doc = ezdxf.readfile(write(tmp_path / "b.dxf", items))
    faces = list(doc.modelspace().query("3DFACE"))
    assert {f.dxf.layer for f in faces} == {"LOD2_ROOF", "LOD2_WALL", "LOD2_GROUND"}
    assert len(faces) == sum(len(r) - 2 for c in cands for _, r in c.faces)
    with pytest.raises(ValueError):
        write(tmp_path / "b.las", items)

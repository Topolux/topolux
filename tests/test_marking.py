"""Marking control points: predicted image positions, roles, import and saving."""

import csv

import numpy as np
import pytest
from synthetic import BROWN, CRS, E0, N0, H, W, make_scene, terrain
from topolux.core.model import Camera, Frame, ImageRecord, Reconstruction
from topolux.georef.marking import MarkingSession
from topolux.io.control import read_control, read_observations_csv
from topolux.sample import SampleSpec, make_sample


def _truth(path):
    return {(o.point, o.image): np.asarray(o.uv, float) for o in read_observations_csv(path)}


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    root = tmp_path_factory.mktemp("marking")
    sc = make_scene(root)
    # the true model, georeferenced in UTM 35N with the scene's local origin as offset
    recon = Reconstruction(cameras={1: Camera(1, "OPENCV", W, H, BROWN[:8], "test")},
                           frame=Frame(CRS, (E0, N0, 0.0)))
    for i, (name, pose) in enumerate(zip(sc.names, sc.poses), 1):
        recon.images[i] = ImageRecord(i, name, name, 1, W, H)
        recon.poses[i] = pose
    recon.point_ids = np.zeros(0, np.int64)
    recon.points = np.zeros((0, 3))
    recon.colors = np.zeros((0, 3), np.uint8)
    recon.errors = np.zeros(0)
    recon.save(root / "model")
    return root, sc, _truth(root / "gcp_obs.csv")


def test_model_predictions(scene):
    root, _, truth = scene
    s = MarkingSession.open(root / "images", root / "gcp.csv", None, CRS, model_dir=root / "model")
    assert s.recon is not None and not s.marks
    for name in s.points:
        sug = s.suggestions(name)
        assert sug and all(x.source == "model" for x in sug)
        seen = {k[1] for k in truth if k[0] == name}
        got = {x.image for x in sug}
        assert seen <= got  # every photo that shows the point is suggested
        for x in sug:
            if (name, x.image) in truth:
                assert np.hypot(*(np.asarray(x.uv) - truth[(name, x.image)])) < 0.05


def test_triangulation_after_two_marks(scene):
    root, _, truth = scene
    s = MarkingSession.open(root / "images", root / "gcp.csv", None, CRS, model_dir=root / "model")
    s.recon.frame = Frame(None)  # an unreferenced model: only the marks can place the point
    assert s.suggestions("G1") == []  # no gps tags were read
    imgs = [k[1] for k in truth if k[0] == "G1"]
    assert len(imgs) >= 3
    s.set_mark("G1", imgs[0], truth[("G1", imgs[0])])
    s.set_mark("G1", imgs[1], truth[("G1", imgs[1])])
    sug = s.suggestions("G1")
    assert sug and all(x.source == "marks" for x in sug)
    assert imgs[0] not in {x.image for x in sug}  # marked photos are left out
    for x in sug:
        if ("G1", x.image) in truth:
            assert np.hypot(*(np.asarray(x.uv) - truth[("G1", x.image)])) < 0.05
    errs = s.mark_errors("G1")
    assert set(errs) == set(imgs[:2]) and max(errs.values()) < 0.05


def test_one_mark_corrects_a_shifted_model(scene):
    root, _, truth = scene
    s = MarkingSession.open(root / "images", root / "gcp.csv", None, CRS, model_dir=root / "model")
    s.recon.frame = Frame(CRS, (E0 + 1.5, N0 - 1.0, 0.0))  # a model georeferenced 1.8 m off
    img = next(k[1] for k in truth if k[0] == "C1")
    far = [np.hypot(*(np.asarray(x.uv) - truth[("C1", x.image)])) for x in s.suggestions("C1")
           if ("C1", x.image) in truth]
    s.set_mark("C1", img, truth[("C1", img)])
    near = [np.hypot(*(np.asarray(x.uv) - truth[("C1", x.image)])) for x in s.suggestions("C1")
            if ("C1", x.image) in truth]
    assert min(far) > 5 and max(near) < max(far) / 3


def _with_ground(s, step=0.5):
    """Give the aligned model tie points on the scene's ground."""
    g = np.arange(-15.0, 45.0, step)
    x, y = np.meshgrid(g, g)
    s.recon.points = np.c_[x.ravel(), y.ravel(), terrain(x, y).ravel()]
    s._height_cache = None


@pytest.mark.parametrize("frame", [Frame(CRS, (E0 + 18.0, N0 - 12.0, -25.0)), Frame(None)])
def test_one_mark_follows_its_line_of_sight_to_the_ground(scene, frame):
    """After one mark the other photos are predicted where its line of sight meets the model.

    This does not depend on the georeferencing: a model placed tens of metres off
    by the photo GPS, or not georeferenced at all, gives the same predictions.
    """
    root, _, truth = scene
    s = MarkingSession.open(root / "images", root / "gcp.csv", None, CRS, model_dir=root / "model")
    _with_ground(s)
    s.recon.frame = frame
    imgs = [k[1] for k in truth if k[0] == "G2"]
    s.set_mark("G2", imgs[-1], truth[("G2", imgs[-1])])
    sug = s.suggestions("G2")
    assert sug and all(x.source == "ray" for x in sug)
    got = {x.image for x in sug}
    assert set(imgs[:-1]) <= got and imgs[-1] not in got
    for x in sug:
        if ("G2", x.image) in truth:
            err = np.hypot(*(np.asarray(x.uv) - truth[("G2", x.image)]))
            assert err < 1.0 and err < x.radius
    # a second mark then triangulates the point
    s.set_mark("G2", imgs[0], truth[("G2", imgs[0])])
    assert all(x.source == "marks" for x in s.suggestions("G2"))


def test_a_mark_on_another_target_is_flagged_against_the_first(scene):
    root, _, truth = scene
    s = MarkingSession.open(root / "images", root / "gcp.csv", None, CRS, model_dir=root / "model")
    _with_ground(s)
    s.recon.frame = Frame(CRS, (E0 + 18.0, N0 - 12.0, -25.0))
    imgs = [k[1] for k in truth if k[0] == "G2"]
    s.set_mark("G2", imgs[0], truth[("G2", imgs[0])])
    s.set_mark("G2", imgs[1], truth[("G2", imgs[1])] + np.array([30.0, -20.0]))
    checks = s.check_marks("G2")
    assert any(c.flagged for c in checks.values())


def test_marked_points_measure_the_model_offset(scene):
    """A model georeferenced with biased GPS: points marked in two photos give the offset for the others."""
    root, _, truth = scene
    s = MarkingSession.open(root / "images", root / "gcp.csv", None, CRS, model_dir=root / "model")
    s.recon.frame = Frame(CRS, (E0 + 2.0, N0 + 1.0, -1.5))
    far = [np.hypot(*(np.asarray(x.uv) - truth[("G4", x.image)])) for x in s.suggestions("G4")
           if ("G4", x.image) in truth]
    for img in [k[1] for k in truth if k[0] == "C1"][:2]:
        s.set_mark("C1", img, truth[("C1", img)])
    near = [np.hypot(*(np.asarray(x.uv) - truth[("G4", x.image)])) for x in s.suggestions("G4")
            if ("G4", x.image) in truth]
    assert min(far) > 10 and max(near) < 0.5


def test_roles_edits_and_round_trip(scene, tmp_path):
    root, _, truth = scene
    s = MarkingSession.open(root / "images", root / "gcp.csv", root / "gcp_obs.csv", CRS)
    assert s.summary()["points"] == 6 and s.summary()["gcp"] == 4 and s.summary()["cp"] == 2
    assert s.summary()["marks"] == len(truth)
    s.set_role("G4", "cp")
    with pytest.raises(ValueError):
        s.set_role("G4", "check")
    first = next(k for k in truth if k[0] == "G2")
    s.remove_mark(*first)
    s.remove_point("C2")
    assert s.dirty
    s.save(tmp_path / "p.csv", tmp_path / "o.csv")
    assert not s.dirty
    cs = read_control(tmp_path / "p.csv", tmp_path / "o.csv", crs=CRS)
    assert set(cs.points) == {"G1", "G2", "G3", "G4", "C1"}
    assert cs.points["G4"].role == "cp" and cs.points["G1"].role == "gcp"
    assert len(cs.observations) == sum(1 for k in truth if k[0] != "C2") - 1
    for o in cs.observations:
        assert np.allclose(o.uv, truth[(o.point, o.image)], atol=0.01)
    assert np.allclose(cs.points["G1"].xyz, s.points["G1"].xyz, atol=1e-4)


def test_import_points_keeps_marks(scene, tmp_path):
    root, _, truth = scene
    s = MarkingSession.open(root / "images", None, None)
    assert not s.points and len(s.photos) == 9
    # a points file in geographic coordinates (lat, lon, h) is read with its CRS
    from topolux.georef.crs import transform

    with open(root / "gcp.csv") as fh:
        rows = list(csv.DictReader(fh))
    xyz = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in rows])
    llh = transform(xyz, CRS, "EPSG:4979")
    p = tmp_path / "geo.csv"
    with p.open("w") as fh:
        fh.write("name,x,y,z\n")
        for r, (lat, lon, h) in zip(rows, llh):
            fh.write(f"{r['name']},{lon:.9f},{lat:.9f},{h:.4f}\n")
    s.set_mark("G1", "IMG_0001.JPG", (10.0, 20.0))
    assert s.import_points(p, crs="EPSG:4979") == 6
    assert s.crs == "EPSG:4979" and s.marks_of("G1") == {"IMG_0001.JPG": (10.0, 20.0)}
    assert abs(s.points["G2"].xyz[0] - llh[1, 1]) < 1e-8


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    root = tmp_path_factory.mktemp("marking_sample")
    spec = SampleSpec(nx=2, ny=3, width=480, height=360, focal_px=560.0, buildings=2)
    make_sample(root, spec, threads=2)
    return root, spec


def test_gps_predictions_before_any_run(sample):
    """Positions, heights and gimbal yaw from the photo tags place the points roughly, with no model."""
    root, spec = sample
    truth = _truth(root / "gcp_obs.csv")
    s = MarkingSession.open(root / "images", root / "gcp.csv", None, "EPSG:32635")
    assert s.recon is None
    s.load_metadata()
    ph = next(iter(s.photos.values()))
    assert ph.gimbal is not None and ph.gimbal[1] <= -60 and ph.rel_alt == pytest.approx(spec.flight_height)
    n = 0
    for name in s.points:
        sug = s.suggestions(name)
        assert all(x.source == "gps" for x in sug)
        for x in sug:
            if (name, x.image) in truth:
                n += 1
                assert x.uv is not None
                # GNSS noise of a few metres at 60 m height
                assert np.hypot(*(np.asarray(x.uv) - truth[(name, x.image)])) < 0.2 * spec.width
    assert n >= len(s.points)


def test_manual_tie_points_mark_save_and_reload(scene, tmp_path):
    root, _, truth = scene
    s = MarkingSession.open(root / "images", root / "gcp.csv", None, CRS, model_dir=root / "model")
    name = s.add_tie_point()
    assert name == "MTP1" and s.add_tie_point() == "MTP2"
    with pytest.raises(ValueError):
        s.add_tie_point("MTP1")
    with pytest.raises(ValueError):
        s.set_role("MTP1", "gcp")  # no coordinates, so it can only be a tie point
    assert s.suggestions("MTP1") == [] or all(x.source != "model" for x in s.suggestions("MTP1"))
    # marked on the spot of G1 in two photos: the other photos get predictions from the marks
    imgs = [k[1] for k in truth if k[0] == "G1"]
    for im in imgs[:2]:
        s.set_mark("MTP1", im, truth[("G1", im)])
    sug = {x.image: x for x in s.suggestions("MTP1")}
    for im in imgs[2:]:
        assert np.hypot(*(np.asarray(sug[im].uv) - truth[("G1", im)])) < 0.5
    assert s.summary()["mtp"] == 2
    s.save(tmp_path / "points.csv", tmp_path / "obs.csv")
    with open(tmp_path / "points.csv") as fh:
        row = next(r for r in csv.DictReader(fh) if r["name"] == "MTP1")
    assert row["role"] == "mtp" and row["x"] == row["y"] == row["z"] == ""
    cs = read_control(tmp_path / "points.csv", tmp_path / "obs.csv", crs=CRS)
    assert cs.points["MTP1"].role == "mtp" and np.isnan(cs.points["MTP1"].xyz).all()
    assert len(cs.observations_of("MTP1")) == 2 and "MTP1" not in cs.surveyed().points
    assert set(cs.tie_points) == {"MTP1", "MTP2"}


def test_tie_point_words_in_csv(tmp_path):
    (tmp_path / "p.csv").write_text("name,x,y,z,role\nA,1,2,3,gcp\nT1,,,,tie\nT2,,,,MTP\n")
    cs = read_control(tmp_path / "p.csv")
    assert [cs.points[n].role for n in ("A", "T1", "T2")] == ["gcp", "mtp", "mtp"]
    (tmp_path / "bad.csv").write_text("name,x,y,z,role\nB,,,,gcp\n")
    with pytest.raises(ValueError):
        read_control(tmp_path / "bad.csv")


def test_points_added_and_edited_by_hand(scene, tmp_path):
    root, _, truth = scene
    s = MarkingSession.open(root / "images", root / "gcp.csv", None, CRS, model_dir=root / "model")
    g1 = s.points["G1"].xyz.copy()
    # a new surveyed point typed by hand, with default accuracies
    assert s.add_point(" N1 ", (g1[0] + 1, g1[1], g1[2])) == "N1"
    assert s.points["N1"].role == "gcp" and s.points["N1"].sigma == (0.02, 0.02, 0.03)
    for bad in [dict(name="N1", xyz=g1), dict(name="", xyz=g1), dict(name="N2", xyz=(1, 2, None)),
                dict(name="N2", xyz=g1, role="mtp"), dict(name="N2", xyz=g1, sigma=(0.01, 0, 0.02))]:
        with pytest.raises(ValueError):
            s.add_point(**bad)
    # renaming carries the marks; coordinates, accuracies and role change in place
    im = next(k[1] for k in truth if k[0] == "G1")
    s.set_mark("G1", im, truth[("G1", im)])
    assert s.edit_point("G1", new_name="A1", xyz=g1 + [0, 0, 0.5], sigma=(0.01, 0.01, 0.02), role="cp") == "A1"
    assert "G1" not in s.points and list(s.marks_of("A1")) == [im]
    assert np.allclose(s.marks_of("A1")[im], truth[("G1", im)])
    assert s.points["A1"].role == "cp" and s.points["A1"].xyz[2] == pytest.approx(g1[2] + 0.5)
    with pytest.raises(ValueError):
        s.edit_point("A1", new_name="N1")
    with pytest.raises(ValueError):
        s.edit_point("A1", xyz=(g1[0], None, g1[2]))
    # a tie point given coordinates becomes a control point
    t = s.add_tie_point()
    assert s.edit_point(t, xyz=g1) == t and s.points[t].role == "gcp"
    s.save(tmp_path / "points.csv", tmp_path / "obs.csv")
    cs = read_control(tmp_path / "points.csv", tmp_path / "obs.csv", crs=CRS)
    assert cs.points["A1"].role == "cp" and cs.points["A1"].sigma == pytest.approx((0.01, 0.01, 0.02))
    assert "N1" in cs.points and cs.observations_of("A1")


def _ground(recon, step=1.0):
    """Tie points on the true terrain, in the model frame."""
    from synthetic import terrain

    xs, ys = np.meshgrid(np.arange(-5.0, 34.0, step), np.arange(-5.0, 34.0, step))
    P = np.stack([xs.ravel(), ys.ravel(), terrain(xs.ravel(), ys.ravel())], axis=1)
    recon.points = P
    recon.point_ids = np.arange(len(P), dtype=np.int64)
    recon.colors = np.zeros((len(P), 3), np.uint8)
    recon.errors = np.zeros(len(P))


def _off(s, truth, name):
    return [np.hypot(*(np.asarray(x.uv) - truth[(name, x.image)])) for x in s.suggestions(name)
            if (name, x.image) in truth]


def test_height_offset_from_the_model_ground(scene):
    """A model whose heights are 25 m off the survey: the ground of the model gives the offset, no marks needed."""
    root, _, truth = scene
    s = MarkingSession.open(root / "images", root / "gcp.csv", None, CRS, model_dir=root / "model")
    _ground(s.recon)
    s.recon.frame = Frame(CRS, (E0, N0, 25.0))
    dz, spread, n = s.height_offset()
    assert n == 6 and abs(dz - 25.0) < 0.6 and spread < 0.6
    near = _off(s, truth, "G2")
    s.recon.points = np.zeros((0, 3))  # without the tie points the height offset stays in the predictions
    s._height_cache = None
    assert s.height_offset() is None
    far = _off(s, truth, "G2")
    assert max(near) < 2.0 and max(far) > 5 * max(near)


def test_expected_area_and_mark_checks(scene):
    root, _, truth = scene
    s = MarkingSession.open(root / "images", root / "gcp.csv", None, CRS, model_dir=root / "model")
    s.recon.frame = Frame(CRS, (E0 + 2.0, N0 - 1.0, 0.0))  # photo GPS 2.2 m off
    first = s.suggestions("G1")
    assert all(x.radius and x.radius >= 6.0 for x in first)
    assert all(np.hypot(*(np.asarray(x.uv) - truth[("G1", x.image)])) < x.radius for x in first
               if ("G1", x.image) in truth)  # the true spot lies inside the expected area
    imgs = [k[1] for k in truth if k[0] == "G1"]
    s.set_mark("G1", imgs[0], truth[("G1", imgs[0])])
    c = s.check_marks("G1")[imgs[0]]
    assert c.source == "model" and not c.others and not c.flagged and c.deviation < c.radius
    for img in imgs[1:3]:
        s.set_mark("G1", img, truth[("G1", img)])
    s.set_mark("G1", imgs[3], tuple(np.asarray(truth[("G1", imgs[3])]) + (40.0, 0.0)))  # another target
    checks = s.check_marks("G1")
    assert checks[imgs[3]].flagged and checks[imgs[3]].others and checks[imgs[3]].deviation > 35
    assert not any(checks[i].flagged for i in imgs[:3])
    assert all(checks[i].error is not None for i in imgs[:4])
    e = s.expected("G1", imgs[3])
    assert e.source == "marks" and np.hypot(*(np.asarray(e.uv) - truth[("G1", imgs[3])])) < 0.5


def test_line_of_sight_after_one_mark(scene):
    root, _, truth = scene
    s = MarkingSession.open(root / "images", root / "gcp.csv", None, CRS, model_dir=root / "model")
    _ground(s.recon)
    s.recon.frame = Frame(None)  # nothing places the point but the mark
    imgs = [k[1] for k in truth if k[0] == "C1"]
    assert s.epipolar("C1", imgs[1]) is None  # no mark yet
    s.set_mark("C1", imgs[0], truth[("C1", imgs[0])])
    for img in imgs[1:]:
        line = s.epipolar("C1", img)
        assert line is not None and len(line) >= 2
        # distance of the true spot to the drawn line
        a, b = line[:-1], line[1:]
        ab = b - a
        t = np.clip(np.sum((truth[("C1", img)] - a) * ab, axis=1) / np.maximum(np.sum(ab * ab, axis=1), 1e-12), 0, 1)
        d = np.hypot(*(a + t[:, None] * ab - truth[("C1", img)]).T)
        assert d.min() < 0.5
    assert s.epipolar("C1", imgs[0]) is None  # not in the marked photo itself
    s.set_mark("C1", imgs[1], truth[("C1", imgs[1])])
    assert s.epipolar("C1", imgs[2]) is None  # two marks: the triangulated point takes over


def test_similarity_after_three_marked_points(scene):
    """Three points marked in two photos each give the transform that places the others."""
    root, sc, truth = scene
    s = MarkingSession.open(root / "images", root / "gcp.csv", None, CRS, model_dir=root / "model")
    s.recon.frame = Frame(CRS, (E0 + 3.0, N0 + 1.0, -2.0))
    for name in ("G1", "G2", "G3"):
        for img in [k[1] for k in truth if k[0] == name][:2]:
            s.set_mark(name, img, truth[(name, img)])
    X = s._model_xyz("G4")
    Xc, sh, sv = s._correction("G4", X)
    assert np.allclose(X, sc.gcp["G4"] - (3.0, 1.0, -2.0), atol=1e-3)
    assert np.allclose(Xc, sc.gcp["G4"], atol=0.05) and sh < 0.2 and sv < 0.2
    assert max(_off(s, truth, "G4")) < 0.5


def test_gps_lists_only_the_nearest_photos_without_heights(tmp_path):
    """Photo tags without a usable height or gimbal angle give the nearest photos only, not every photo."""
    from topolux.core.model import ControlPoint
    from topolux.georef import crs as crsmod
    from topolux.georef.marking import GPS_NEAREST, _Photo

    s = MarkingSession(tmp_path, crs="EPSG:32635")
    s.points["G1"] = ControlPoint("G1", (500000.0, 4500000.0, 120.0))
    s.points["T1"] = ControlPoint("T1", (None, None, None), role="mtp")
    assert s.gps_problem("G1") == "positions"
    lat0, lon0, _ = crsmod.transform(np.array([[500000.0, 4500000.0, 120.0]]), "EPSG:32635", "EPSG:4979")[0]
    k = 1.0 / 111_320.0
    for i in range(10):
        for j in range(30):  # a grid of photos 20 m apart, the point near its middle
            n = f"IMG_{i:02d}{j:02d}.JPG"
            s.photos[n] = _Photo(n, tmp_path / n, 4000, 3000, lat0 + (i - 5) * 20 * k,
                                 lon0 + (j - 15) * 20 * k / np.cos(np.radians(lat0)), alt=None, focal_px=3000.0)
    sug = s.suggestions("G1")
    assert len(sug) == GPS_NEAREST
    assert sug[0].image == "IMG_0515.JPG" and all(x.uv is None for x in sug)
    assert [x.distance for x in sug] == sorted(x.distance for x in sug)
    assert s.gps_problem("G1") is None
    assert s.gps_problem("T1") == "tie"
    # a photo height below the point (other height reference) is not used as a flight height
    for p in s.photos.values():
        p.alt = 100.0
    assert len(s.suggestions("G1")) == GPS_NEAREST
    # with the flight height, the footprint of each photo decides
    for p in s.photos.values():
        p.alt = 220.0
    near = s.suggestions("G1")
    assert 0 < len(near) < 300 and all(x.distance < 1.5 * 100 * 4000 / 6000 for x in near)
    s.points["G2"] = ControlPoint("G2", (600000.0, 4600000.0, 120.0))
    assert s.gps_problem("G2") == "far"
    s.crs = None
    assert s.gps_problem("G1") == "crs"

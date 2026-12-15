"""Marking control points: predicted image positions, roles, import and saving."""

import csv

import numpy as np
import pytest
from synthetic import BROWN, CRS, E0, N0, H, W, make_scene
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

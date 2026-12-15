"""Separate SfM models of one project: describing them and joining them into the main model."""

import numpy as np
import pytest
from synthetic import BROWN, H, W, look_down, terrain
from topolux.core.camera import project
from topolux.core.model import (
    Camera,
    ControlObservation,
    ControlPoint,
    ControlSet,
    Frame,
    ImageRecord,
    Observations,
    Pose,
    Reconstruction,
)
from topolux.georef.helmert import Similarity
from topolux.georef.solve import GeorefResult
from topolux.sfm.blocks import describe, join_models, merge_into

MARKS = {"T1": (4.0, 5.0), "T2": (24.0, 4.0), "T3": (5.0, 23.0), "T4": (22.0, 22.0)}
CRS = "EPSG:32635"


def _rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _block(ids, names, centres, first_point=1):
    cam = Camera(1, "OPENCV", W, H, BROWN[:8], "test")
    recon = Reconstruction(cameras={1: cam})
    gx, gy = np.meshgrid(np.linspace(-4, 32, 25), np.linspace(-4, 32, 25))
    pts = np.stack([gx.ravel(), gy.ravel(), terrain(gx.ravel(), gy.ravel())], 1)
    pids = np.arange(len(pts), dtype=np.int64) + first_point
    for i, name, C in zip(ids, names, centres):
        R = look_down(0.0)
        pose = Pose(R, -R @ C)
        recon.images[i] = ImageRecord(i, name, name, 1, W, H)
        recon.poses[i] = pose
        uv, z = project(pts, pose.R, pose.t, BROWN)
        ok = (z > 0) & (uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H)
        recon.observations[i] = Observations(uv[ok], pids[ok])
    recon.point_ids, recon.points = pids, pts
    recon.colors = np.zeros((len(pts), 3), np.uint8)
    recon.errors = np.zeros(len(pts))
    return recon


def _marks(recons):
    obs = []
    for recon in recons:
        for i, p in recon.poses.items():
            for name, (x, y) in MARKS.items():
                X = np.array([[x, y, terrain(x, y)]])
                uv, z = project(X, p.R, p.t, BROWN)
                if z[0] > 0 and 0 < uv[0, 0] < W and 0 < uv[0, 1] < H:
                    obs.append(ControlObservation(name, recon.images[i].name, tuple(uv[0])))
    return ControlSet(None, {n: ControlPoint(n, np.full(3, np.nan), role="mtp") for n in MARKS}, obs)


def _scene():
    xs = [(x, y, 90.0) for y in (8.0, 20.0) for x in (6.0, 14.0, 22.0)]  # 40 m above the ground
    main = _block([1, 2, 3], ["air/a1.jpg", "air/a2.jpg", "air/a3.jpg"], np.array(xs[:3]))
    true_other = _block([4, 5, 6], ["ground/g1.jpg", "ground/g2.jpg", "ground/g3.jpg"], np.array(xs[3:]),
                        first_point=1)
    marks = _marks([main, true_other])
    # the other model in its own frame: scaled, turned and moved
    T = Similarity(0.37, _rot(0.8), np.array([5.0, -3.0, 2.0]))
    other = true_other.transform(T.s, T.R, T.t, Frame())
    return main, true_other, other, marks


def test_describe_counts_photos_per_folder():
    main, *_ = _scene()
    d = describe(main)
    assert d["images"] == 3 and d["folders"] == {"air": 3}
    assert d["names"] == ["air/a1.jpg", "air/a2.jpg", "air/a3.jpg"]


def test_join_by_points_marked_in_both_models():
    main, true_other, other, marks = _scene()
    res = join_models(main, [other], marks)
    assert res.joined[0]["joined"] and res.joined[0]["by"] == "shared points"
    assert res.left_out == []
    j = res.recon
    assert sorted(j.poses) == [1, 2, 3, 4, 5, 6]
    for i in (4, 5, 6):
        assert np.allclose(j.poses[i].center, true_other.poses[i].center, atol=1e-6)
    # point ids stay unique and every observation finds its point
    assert len(np.unique(j.point_ids)) == len(j.point_ids)
    for o in j.observations.values():
        assert (j.point_index(o.point_ids[o.point_ids >= 0]) >= 0).all()


def test_no_join_without_marks_or_placement():
    main, _, other, marks = _scene()
    few = ControlSet(None, {n: marks.points[n] for n in ("T1", "T2")},
                     [o for o in marks.observations if o.point in ("T1", "T2")])
    res = join_models(main, [other], few)
    assert not res.joined[0]["joined"]
    assert res.left_out == ["ground/g1.jpg", "ground/g2.jpg", "ground/g3.jpg"]
    assert sorted(res.recon.poses) == [1, 2, 3]


def test_join_by_each_model_placed_in_the_crs():
    """A model with its own control points (or positions) joins a georeferenced main model."""
    main, true_other, other, _ = _scene()
    world = Similarity(2.0, _rot(0.3), np.array([1000.0, 2000.0, 50.0]))  # main frame -> CRS (true coordinates)
    off_main, off_other = np.array([900.0, 1900.0, 0.0]), np.array([1000.0, 2050.0, 10.0])

    def place(recon, target):
        if recon is main:
            T, off = world, off_main
        else:  # the other model: undo its own frame, then as the main model
            inv = Similarity(1 / 0.37, _rot(0.8).T, -(_rot(0.8).T @ np.array([5.0, -3.0, 2.0])) / 0.37)
            T = Similarity(world.s * inv.s, world.R @ inv.R, world.s * world.R @ inv.t + world.t)
            off = off_other
        S = Similarity(T.s, T.R, T.t - off)
        frame = Frame(target or CRS, tuple(off))
        return GeorefResult(recon.transform(S.s, S.R, S.t, frame), S, "positions", frame)

    res = join_models(main, [other], None, place(main, CRS), place)
    assert res.joined[0]["joined"] and res.joined[0]["by"].startswith("own georeference")
    for i in (4, 5, 6):
        assert np.allclose(res.recon.poses[i].center, true_other.poses[i].center, atol=1e-6)


def test_merge_keeps_main_photos():
    main, true_other, other, _ = _scene()
    both = _block([1, 9], ["air/a1.jpg", "x.jpg"], np.array([[6.0, 8.0, 90.0], [9.0, 9.0, 90.0]]))
    out = merge_into(main, both, Similarity(1.0, np.eye(3), np.zeros(3)))
    assert sorted(out.poses) == [1, 2, 3, 9]
    assert out.poses[1] is main.poses[1]


def test_sfm_stage_keeps_further_models(tmp_path):
    from topolux.core.model import ImageSet
    from topolux.stages.sfm import load_models, save_models

    main, _, other, _ = _scene()
    images = ImageSet()
    for r in (main, other):
        for i, im in r.images.items():
            images.images[i] = im
    images.images[7] = ImageRecord(7, "loose.jpg", "loose.jpg", 1, W, H)
    (tmp_path / "model").mkdir()
    models = save_models(tmp_path, main, [other], images)
    assert [m["images"] for m in models] == [3, 3]
    back = load_models(tmp_path / "model")
    assert len(back) == 1 and sorted(back[0].poses) == [4, 5, 6]
    import json

    meta = json.loads((tmp_path / "models.json").read_text())
    assert meta["unregistered"] == ["loose.jpg"]
    assert meta["models"][1]["folders"] == {"ground": 3}


@pytest.mark.parametrize("n_marks", [3, 4])
def test_three_shared_points_are_enough(n_marks):
    main, true_other, other, marks = _scene()
    keep = list(MARKS)[:n_marks]
    sub = ControlSet(None, {n: marks.points[n] for n in keep}, [o for o in marks.observations if o.point in keep])
    res = join_models(main, [other], sub)
    assert res.joined[0]["joined"]


def test_air_rtk_and_ground_photos_with_their_own_control_in_one_datum():
    """A model of photos with RTK positions and a separate model of photos without positions but with
    at least three control points of its own end up together in the CRS of the control."""
    from dataclasses import replace

    from topolux.core.model import PositionPrior
    from topolux.georef import crs as crsmod
    from topolux.georef.solve import georeference
    from topolux.stages.georef import join_further_models

    E0, N0 = 500_000.0, 4_400_000.0
    main, true_other, other, marks = _scene()
    # RTK positions on the air photos, nothing on the ground photos
    for i, C in zip(main.registered_ids, main.centers(main.registered_ids)):
        lat, lon, h = crsmod.transform(np.array([[C[0] + E0, C[1] + N0, C[2]]]), CRS, "EPSG:4979")[0]
        main.images[i] = replace(main.images[i], prior=PositionPrior(lat, lon, h, (0.02, 0.02, 0.03), "rtk"))
    # the air model in its own SfM frame
    T = Similarity(2.5, _rot(-0.4), np.array([-7.0, 3.0, 1.0]))
    main = main.transform(T.s, T.R, T.t, Frame())
    # surveyed control points, measured only in the ground photos
    obs = [o for o in marks.observations if o.image.startswith("ground/")]
    points = {n: ControlPoint(n, np.array([x + E0, y + N0, terrain(x, y)]), (0.01, 0.01, 0.01), "gcp")
              for n, (x, y) in MARKS.items()}
    control = ControlSet(CRS, points, obs)

    def place(r, target):
        return georeference(r, control, target, "auto", 3.0, 500, "auto")

    recon, joined = join_further_models(main, [other], obs, control, place, CRS, None)
    assert joined.joined and joined.joined[0]["by"].startswith("own georeference")
    res = place(recon, CRS)
    assert res.frame.crs == CRS
    ids = sorted(true_other.registered_ids)
    got = res.recon.centers(ids) + np.asarray(res.frame.offset)
    want = true_other.centers(ids) + [E0, N0, 0.0]
    assert np.abs(got - want).max() < 0.05
    air = sorted(i for i in res.recon.registered_ids if i not in ids)
    assert len(air) == 3

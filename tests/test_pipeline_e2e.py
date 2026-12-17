"""End-to-end run on a synthetic survey with a fake SfM engine."""

import json
import os

import numpy as np
import pytest

pytest.importorskip("pyproj")

import topolux  # noqa: E402
from synthetic import CRS, E0, N0, FakeSfm, make_scene, terrain, texture  # noqa: E402
from topolux.core.registry import SFM_BACKENDS  # noqa: E402
from topolux.io.pointcloud import read_las  # noqa: E402
from topolux.raster.geotiff import read_geotiff  # noqa: E402


def write_config(root, ortho_resolution=0.1):
    """Project file of the synthetic survey (fake SfM engine, GCPs, positions)."""
    (root / "topolux.toml").write_text(f"""
[project]
name = "synthetic"
images = "images"
workdir = "out"
[crs]
target = "{CRS}"
[positions]
source = "file"
file = "positions.csv"
[control]
file = "gcp.csv"
observations = "gcp_obs.csv"
[sfm]
backend = "fake"
[dense]
# the synthetic textures are smooth and periodic, which no stereo matcher handles;
# these tests check the stages after dense matching on the exact tie points
backend = "sparse"
[dsm]
resolution = 0.5
fill_iterations = 8
[ortho]
resolution = {ortho_resolution}
image_scale = 1.0
[compute]
threads = 2
""")


@pytest.fixture(scope="module")
def survey(tmp_path_factory):
    root = tmp_path_factory.mktemp("survey")
    scene = make_scene(root)
    FakeSfm.scene = scene
    SFM_BACKENDS.register("fake")(FakeSfm)
    write_config(root)
    project = topolux.Project(root)
    ctx = project.run()
    return root, scene, project, ctx


def test_georef_accuracy(survey):
    root, scene, project, ctx = survey
    acc = json.loads(ctx.artifacts["accuracy"].read_text())
    assert acc["method"] == "both"
    assert acc["target_crs"] == CRS
    assert acc["cp_stats"]["n"] == 2
    assert acc["cp_stats"]["rmse_xyz"] < 0.01
    assert acc["camera_positions"]["rmse_xyz"] < 0.02
    assert acc["scale"] == pytest.approx(1 / 0.13, rel=1e-4)


def test_dsm_matches_terrain(survey):
    root, scene, project, ctx = survey
    dsm, geo = read_geotiff(ctx.artifacts["dsm"])
    assert geo.crs == CRS and geo.res == 0.5
    rows, cols = np.nonzero(dsm > -9000)
    x = geo.x_left + (cols + 0.5) * geo.res - E0
    y = geo.y_top - (rows + 0.5) * geo.res - N0
    inner = (x > 2) & (x < 26) & (y > 2) & (y < 26)
    err = dsm[rows[inner], cols[inner]] - terrain(x[inner], y[inner])
    assert inner.sum() > 1000
    assert np.median(np.abs(err)) < 0.1


def test_ortho_colours(survey):
    root, scene, project, ctx = survey
    rgba, geo = read_geotiff(ctx.artifacts["ortho"])
    assert rgba.shape[2] == 4 and geo.res == 0.1
    rows, cols = np.nonzero(rgba[:, :, 3] == 255)
    x = geo.x_left + (cols + 0.5) * geo.res - E0
    y = geo.y_top - (rows + 0.5) * geo.res - N0
    inner = (x > 4) & (x < 24) & (y > 4) & (y < 24)
    assert inner.mean() > 0.2
    diff = np.abs(rgba[rows[inner], cols[inner], :3].astype(float) - texture(x[inner], y[inner]))
    assert np.median(diff) < 25


def test_report_and_cache(survey):
    root, scene, project, ctx = survey
    html = ctx.artifacts["report"].read_text()
    assert "Check points" in html and "synthetic" in html
    # the point residuals and the RMSE as a table beside the report
    import csv

    with open(ctx.artifacts["report"].parent / "accuracy.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert 'href="accuracy.csv"' in html
    assert {r["name"] for r in rows if r["role"] == "cp"} == set(scene.cp) | {"RMSE"}
    assert {r["name"] for r in rows if r["role"] == "gcp"} == set(scene.gcp) | {"RMSE"}
    assert all(float(r["dxy"]) < 0.1 for r in rows)
    # Pix4D-style quality content: overlap, photo counts, residuals, parameter precision, PDF
    rep = json.loads((ctx.artifacts["report"].parent / "report.json").read_text())
    assert rep["overlap"]["method"] == "visibility" and rep["overlap"]["median"] >= 2
    assert (ctx.artifacts["report"].parent / "overlap.png").is_file()
    assert len(rep["photos"]["rows"]) == len(scene.names) and rep["photos"]["summary"]["tie_points_median"] > 0
    assert sum(rep["residuals"]["histogram"]["counts"]) > 0 and rep["residuals"]["cameras"]
    assert rep["precision"]["sigma0"] > 0 and rep["precision"]["positions"]["n"] == len(scene.names)
    assert rep["georef"]["intrinsics"][0]["sigma"]["fx"] > 0
    for title in ("Reprojection errors", "Photos", "Camera calibration", "Coordinate system", "Central meridian",
                  "Processing parameters", "Matching and alignment", "Software"):
        assert title in html
    # the coordinate system and the settings of the run, also in report.json
    assert rep["crs"]["target"] == CRS and rep["crs"]["name"]
    assert rep["crs"]["inputs"] and rep["crs"]["products"]
    assert dict(rep["software"])["Topolux"]
    titles = [g["title"] for g in rep["parameters"]]
    assert "Matching and alignment" in titles and "Dense matching" in titles
    pdf = ctx.artifacts["report"].parent / "report.pdf"
    assert pdf.read_bytes()[:4] == b"%PDF" and 'href="report.pdf"' in html
    st = {r["stage"]: r for r in project.status()}
    assert all(st[s]["done"] for s in ("import", "control", "sfm", "georef", "dense", "dsm", "ortho", "report"))
    # second run is fully cached
    before = json.loads((root / "out" / "manifest.json").read_text())["stages"]["sfm"]["finished"]
    project.run()
    after = json.loads((root / "out" / "manifest.json").read_text())["stages"]["sfm"]["finished"]
    assert before == after


def test_dtm_on_bare_ground(survey):
    root, scene, project, ctx = survey
    dtm, geo = read_geotiff(ctx.artifacts["dtm"])
    rows, cols = np.nonzero(dtm > -9000)
    x = geo.x_left + (cols + 0.5) * geo.res - E0
    y = geo.y_top - (rows + 0.5) * geo.res - N0
    inner = (x > 2) & (x < 26) & (y > 2) & (y < 26)
    err = dtm[rows[inner], cols[inner]] - terrain(x[inner], y[inner])
    assert np.median(np.abs(err)) < 0.1
    _, _, cls = read_las(ctx.artifacts["ground_las"], with_classification=True)
    assert (cls == 2).mean() > 0.95


def test_copc_copies_of_the_clouds(survey, tmp_path):
    from topolux.core.pipeline import Context
    from topolux.io.laz import read_laz
    from topolux.stages.clouds import CloudsStage

    root, scene, project, ctx = survey
    assert "dense_las" in ctx.artifacts and "ground_las" in ctx.artifacts
    # by default only the most complete cloud is copied: it holds every point of the others, with classes
    final = "classified" if "classified_las" in ctx.artifacts else "ground"
    copies = sorted(k for k in ctx.artifacts if k.endswith(("_copc", "_laz")))
    assert copies == [f"{final}_copc"]
    assert sorted(p.name for p in (project.config.workdir / "clouds").glob("*.laz")) == [f"{final}.copc.laz"]
    # every cloud on request
    cfg = project.config.model_copy(deep=True)
    cfg.cloud.export = "all"
    run = Context(cfg, tmp_path)
    run.artifacts.update({k: ctx.artifacts[k] for k in ("oriented", "dense_las", "ground_las")})
    out = CloudsStage().run(run)
    for src, name in (("dense_las", "dense_copc"), ("ground_las", "ground_copc")):
        xyz, rgb, cls = read_las(ctx.artifacts[src], with_classification=True)
        got, grgb, gcls = read_laz(out[name], with_classification=True)
        assert out[name].name.endswith(".copc.laz") and len(got) == len(xyz)
        assert np.allclose(np.sort(got[:, 2]), np.sort(xyz[:, 2]), atol=0.0011)
        assert np.array_equal(np.bincount(gcls), np.bincount(cls))


def test_cloud_files_log_what_was_written(survey, tmp_path, monkeypatch, caplog):
    """A cloud too large for one COPC file is written as LAZ, and the log names the LAZ file."""
    import logging

    from topolux.core import memory
    from topolux.core.pipeline import Context
    from topolux.stages.clouds import CloudsStage

    root, scene, project, ctx = survey
    run = Context(project.config, tmp_path)
    run.artifacts.update({k: ctx.artifacts[k] for k in ("oriented", "dense_las")})
    monkeypatch.setattr(memory, "fits", lambda *a, **k: False)
    with caplog.at_level(logging.INFO, logger="topolux"):
        out = CloudsStage().run(run)
    assert out["dense_laz"].name == "dense.laz" and "dense_copc" not in out
    assert "cloud.las: written as dense.laz" in caplog.text and "copc: dense" not in caplog.text


def test_tiled_ortho_matches_one_pass(survey):
    from topolux.core.model import Reconstruction
    from topolux.raster import tiles
    from topolux.raster.ortho import build_ortho

    root, scene, project, ctx = survey
    recon = Reconstruction.load(ctx.artifacts["oriented"])
    dsm, spec = tiles.open_grid(ctx.artifacts["dsm_grid"])
    kw = dict(resolution=0.1, image_root=root / "images", image_scale=1.0)
    one = build_ortho(recon, dsm, spec, **kw)
    assert one.spec.nrows > 256 and one.spec.ncols > 256
    parts = np.zeros_like(one.rgba)

    def sink(w, rgba):
        parts[w.core] = rgba

    tiled = build_ortho(recon, dsm, spec, tile=256, sink=sink, cache_images=2, **kw)
    assert tiled.rgba is None and tiled.used.keys() == one.used.keys()
    same_alpha = parts[:, :, 3] == one.rgba[:, :, 3]
    assert same_alpha.mean() > 0.999
    diff = np.abs(parts[:, :, :3].astype(int) - one.rgba[:, :, :3])[same_alpha & (parts[:, :, 3] > 0)]
    assert np.percentile(diff, 99) <= 1


def test_textured_mesh(survey):
    from PIL import Image
    from topolux.mesh import read_obj

    root, scene, project, ctx = survey
    mesh, uv = read_obj(ctx.artifacts["mesh"])
    off = np.array([float(x) for x in (ctx.artifacts["mesh"].parent / "mesh_offset.xyz").read_text().split()])
    v = mesh.vertices + off - [E0, N0, 0.0]
    inner = (v[:, 0] > 2) & (v[:, 0] < 26) & (v[:, 1] > 2) & (v[:, 1] < 26)
    assert inner.sum() > 1000
    assert np.median(np.abs(v[inner, 2] - terrain(v[inner, 0], v[inner, 1]))) < 0.1
    m = ctx.metrics["mesh"]
    assert m["textured_faces"] > 0.8 * m["faces"]
    page = np.asarray(Image.open(ctx.artifacts["mesh"].parent / "mesh_texture_0.jpg"))
    c = v[mesh.faces].mean(1)
    f = np.nonzero((c[:, 0] > 5) & (c[:, 0] < 23) & (c[:, 1] > 5) & (c[:, 1] < 23))[0]
    uvc = uv[f].mean(1)
    assert not (ctx.artifacts["mesh"].parent / "mesh_texture_1.jpg").exists()  # one atlas page at this size
    col = page[((1 - uvc[:, 1]) * page.shape[0]).astype(int).clip(0, page.shape[0] - 1),
               (uvc[:, 0] * page.shape[1]).astype(int).clip(0, page.shape[1] - 1)].astype(float)
    err = np.abs(col - texture(c[f, 0], c[f, 1])).mean(1)
    assert np.median(err) < 25
    assert "Mesh (dsm)" in ctx.artifacts["report"].read_text()


def test_contours_and_volume(survey, tmp_path):
    from topolux.vector import read_vector

    root, scene, project, ctx = survey
    lines = read_vector(ctx.artifacts["contours"])[0]
    assert lines.crs == CRS and len(lines.features) > 5
    assert ctx.artifacts["contours_dxf"].exists()
    # a square in the middle of the survey against a level base 2 m below the lowest ground
    x0, x1, y0, y1 = 6.0, 22.0, 6.0, 22.0
    poly = tmp_path / "square.geojson"
    ring = [[E0 + x0, N0 + y0], [E0 + x1, N0 + y0], [E0 + x1, N0 + y1], [E0 + x0, N0 + y1], [E0 + x0, N0 + y0]]
    poly.write_text(json.dumps({"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": CRS}},
                                "features": [{"type": "Feature", "properties": {"name": "sq"},
                                              "geometry": {"type": "Polygon", "coordinates": [ring]}}]}))
    xs, ys = np.meshgrid(np.linspace(x0, x1, 801)[:-1] + 0.01, np.linspace(y0, y1, 801)[:-1] + 0.01)
    base = float(terrain(xs, ys).min()) - 2.0
    exact = float((terrain(xs, ys) - base).mean()) * (x1 - x0) * (y1 - y0)
    (v,) = project.volume(poly, "dtm", "fixed", base_z=base)
    assert v["polygon"] == "sq" and v["area_m2"] == pytest.approx(256.0)
    assert abs(v["net_m3"] - exact) / exact < 0.02


def test_measure_on_the_project(survey, tmp_path):
    root, scene, project, ctx = survey
    assert set(project.surfaces()) == {"DSM", "DTM"}
    p = project.measure("point", [E0 + 14.0, N0 + 14.0])
    assert p.result["z_dtm"] == pytest.approx(terrain(14.0, 14.0), abs=0.15)
    d = project.measure("distance", [[E0 + 6.0, N0 + 14.0], [E0 + 22.0, N0 + 14.0]], surface="dtm", save=True)
    assert d.result["length_2d_m"] == pytest.approx(16.0) and d.result["surface_length_m"] >= 16.0
    assert d.options == {"surface": "DTM"} and d.id == 1
    ring = [[E0 + 6.0, N0 + 6.0], [E0 + 22.0, N0 + 6.0], [E0 + 22.0, N0 + 22.0], [E0 + 6.0, N0 + 22.0]]
    a = project.measure("area", ring, save=True, name="square")
    assert a.result["area_2d_m2"] == pytest.approx(256.0) and a.result["surface_area_m2"] > 256.0
    sec = project.measure("sections", ring[:2], interval=4.0, width=6.0)
    assert len(sec.details["sections"]) == 5 and sec.details["surfaces"] == ["DSM", "DTM"]
    v = project.measure("volume", ring, base="fixed", base_z=-50.0)
    assert v.result["net_m3"] > 0 and v.result["uncertainty_m3"] > 0
    store = project.measurements()
    assert [m.name for m in store] == ["Distance 1", "square"] and store.crs == CRS
    out = project.export_measurements(tmp_path / "m.gpkg")
    from topolux.vector import read_vector

    assert {ly.name for ly in read_vector(out)} == {"measure_lines", "measure_polygons"}


def test_measure_cli(survey, tmp_path, capsys):
    from topolux.cli import main

    root, scene, project, ctx = survey
    a, b = f"{E0 + 6.0},{N0 + 10.0}", f"{E0 + 22.0},{N0 + 10.0}"
    assert main(["measure", "distance", a, b, "-c", str(root), "--surface", "dtm", "--save", "--name", "road"]) == 0
    out = capsys.readouterr().out
    assert "road" in out and "horizontal length" in out and "16.000 m" in out
    dxf = tmp_path / "sec.dxf"
    assert main(["measure", "sections", a, b, "-c", str(root), "--interval", "8", "--width", "4",
                 "--dxf", str(dxf), "--csv", str(tmp_path / "sec.csv")]) == 0
    assert dxf.exists() and (tmp_path / "sec_sheet.dxf").exists() and (tmp_path / "sec.csv").exists()
    assert main(["measure", "profile", a, b, "-c", str(root), "--csv", str(tmp_path / "p.csv")]) == 0
    assert (tmp_path / "p.csv").read_text().startswith("chainage_m,x,y,z_dsm,z_dtm")
    poly = tmp_path / "sq.geojson"
    ring = [[E0 + 6, N0 + 6], [E0 + 12, N0 + 6], [E0 + 12, N0 + 12], [E0 + 6, N0 + 6]]
    poly.write_text(json.dumps({"type": "Feature", "properties": {"name": "pit"},
                                "crs": {"type": "name", "properties": {"name": CRS}},
                                "geometry": {"type": "Polygon", "coordinates": [ring]}}))
    assert main(["measure", "area", "--file", str(poly), "-c", str(root), "--json", str(tmp_path / "a.json")]) == 0
    (row,) = json.loads((tmp_path / "a.json").read_text())
    assert row["name"] == "pit" and row["result"]["area_2d_m2"] == pytest.approx(18.0)
    capsys.readouterr()
    assert main(["measure", "list", "-c", str(root)]) == 0
    assert "road (distance" in capsys.readouterr().out
    rid = [m.id for m in project.measurements() if m.name == "road"][0]
    assert main(["measure", "export", str(tmp_path / "m.csv"), "-c", str(root), "--ids", str(rid)]) == 0
    assert len((tmp_path / "m.csv").read_text().splitlines()) == 2
    assert main(["measure", "delete", str(rid), "-c", str(root)]) == 0
    assert "road" not in [m.name for m in project.measurements()]


def test_vectors_on_the_project(survey, tmp_path):
    root, scene, project, ctx = survey
    store = project.vectors()
    assert store.crs == CRS and len(store) == 0
    store.add_layer("Plots", "polygon", fields={"crop": "text"})
    ring = [[E0 + 6.0, N0 + 6.0], [E0 + 22.0, N0 + 6.0], [E0 + 22.0, N0 + 22.0], [E0 + 6.0, N0 + 22.0]]
    project.add_vector("Plots", ring, {"crop": "wheat"})
    store.add_layer("Fence", "line")
    f = project.add_vector("Fence", [[E0 + 6.0, N0 + 14.0], [E0 + 22.0, N0 + 14.0]], height="dtm", step=2.0)
    assert len(f.coords) == 9 and f.has_z
    xs = f.coords[:, 0] - E0
    assert f.coords[:, 2] == pytest.approx(terrain(xs, np.full_like(xs, 14.0)), abs=0.15)
    stats = project.vector_stats("Plots", "dtm", save=True)
    assert stats[0]["id"] == 1 and stats[0]["count"] > 0
    xs, ys = np.meshgrid(np.linspace(6, 22, 161), np.linspace(6, 22, 161))
    assert stats[0]["mean"] == pytest.approx(float(terrain(xs, ys).mean()), abs=0.1)
    lay = project.vectors().layer("Plots")
    assert lay.fields["dtm_mean"] == "REAL" and lay.features[0].props["dtm_mean"] == pytest.approx(stats[0]["mean"])
    assert set(project.index_rasters()) >= {"dsm", "dtm"}
    out = project.export_vectors(tmp_path / "v.gpkg")
    names = {ly.name for ly in read_vector_layers(out)}
    assert names == {"Plots", "Fence"}
    assert project.import_vectors(out, "copy") == ["copy Plots", "copy Fence"]
    with pytest.raises(FileNotFoundError):
        project.vector_stats("Plots", "ndvi")


def read_vector_layers(path):
    from topolux.vector import read_vector

    return read_vector(path)


def test_vector_cli(survey, tmp_path, capsys):
    from topolux.cli import main

    root, scene, project, ctx = survey
    c = ["-c", str(root)]
    assert main(["vector", "new", "Wells", "-g", "point", "--field", "depth:real", *c]) == 0
    a, b = f"{E0 + 8.0},{N0 + 8.0}", f"{E0 + 12.0},{N0 + 9.0}"
    assert main(["vector", "add", "Wells", a, b, "--attr", "depth=12.5", "--height", "dsm", *c]) == 0
    wells = project.vectors().layer("Wells")
    assert [f.props["depth"] for f in wells.features] == [12.5, 12.5] and all(f.has_z for f in wells.features)
    assert main(["vector", "new", "Plot", "-g", "polygon", *c]) == 0
    ring = [f"{E0 + x},{N0 + y}" for x, y in ((6, 6), (12, 6), (12, 12), (6, 12))]
    assert main(["vector", "add", "Plot", *ring, *c]) == 0
    capsys.readouterr()
    assert main(["vector", "layers", "--features", *c]) == 0
    out = capsys.readouterr().out
    assert "Wells  (Point, 2 features" in out and "depth=12.500" in out
    assert main(["vector", "stats", "Plot", "--index", "dsm", "--json", str(tmp_path / "s.json"), *c]) == 0
    (row,) = json.loads((tmp_path / "s.json").read_text())
    assert row["count"] > 0 and "dsm" in capsys.readouterr().out
    assert main(["vector", "export", str(tmp_path / "w.shp"), "--layers", "Wells,Plot", *c]) == 0
    assert (tmp_path / "w_Wells.shp").exists() and (tmp_path / "w_Plot.dbf").exists()
    assert main(["vector", "import", str(tmp_path / "w_Wells.shp"), "--name", "Wells again", *c]) == 0
    assert len(project.vectors().layer("Wells again").features) == 2
    assert main(["vector", "rx", "Plot", "--index", "dtm", "--cell", "2", "--zones", "2", "--rates", "50,40",
                 "--out", str(tmp_path / "rx.shp"), "--layer", "Rx", *c]) == 0
    out = capsys.readouterr().out
    assert "zone 1" in out and "zone 2" in out and "rate 50.000" in out
    assert (tmp_path / "rx.shp").exists() and len(project.vectors().layer("Rx").features) == 9
    assert main(["vector", "delete", "Wells", "1", *c]) == 0
    assert [f.id for f in project.vectors().layer("Wells").features] == [2]
    assert main(["vector", "delete", "Wells again", *c]) == 0
    assert "Wells again" not in project.vectors().names()
    assert main(["vector", "add", "Plot", a, *c]) == 1  # a polygon needs three vertices


def test_draw_on_the_project(survey, tmp_path, capsys):
    from topolux.cli import main
    from topolux.vector import read_vector

    root, scene, project, ctx = survey
    rays = project.photo_rays()
    ids = rays.recon.registered_ids
    i = ids[len(ids) // 2]
    cam = rays.camera(i)
    pick = project.pick(i, cam.width / 2, cam.height / 2, snap_px=0)
    x, y = pick.point[:2] - [E0, N0]
    assert pick.kind == "surface" and pick.point[2] == pytest.approx(float(terrain(x, y)), abs=0.1)
    views = project.views(pick.point)
    assert len(views) >= 2 and all(w.visible for w in views)
    mine = next(w for w in views if w.image_id == i)
    assert mine.u == pytest.approx(cam.width / 2, abs=0.5) and mine.v == pytest.approx(cam.height / 2, abs=0.5)
    assert project.mesh_index() is project.mesh_index()  # opened once
    part = project.mesh_index((E0 + 8, N0 + 8, E0 + 20, N0 + 20))
    assert 0 < part.n_faces < project.mesh_index().n_faces

    assert "BINA" in project.add_cadastre_layers("tr") and project.add_cadastre_layers("tr") == []
    rng = np.random.default_rng(0)
    ring = np.array([[10, 10], [18, 10.2], [17.9, 16], [10.1, 15.8]]) + rng.normal(0, 0.05, (4, 2))
    f = project.draw("BINA", np.c_[ring + [E0, N0], np.zeros(4)], {"kat": 2}, square=True, height="dtm")
    v = f.parts[0]
    for k in range(4):
        a, b = v[k - 1, :2] - v[k, :2], v[(k + 1) % 4, :2] - v[k, :2]
        assert abs(a @ b) / np.linalg.norm(a) / np.linalg.norm(b) < 1e-9
    assert v[:, 2] == pytest.approx(terrain(v[:, 0] - E0, v[:, 1] - N0), abs=0.15)
    assert project.vectors().layer("BINA").features[0].props["kat"] == 2

    c = ["-c", str(root)]
    name = rays.name(i)
    capsys.readouterr()
    assert main(["draw", "pick", name, str(cam.width / 2), str(cam.height / 2), "--snap-px", "0", *c]) == 0
    assert f"{pick.point[0]:.3f}" in capsys.readouterr().out
    xyz = ",".join(f"{t:.4f}" for t in pick.point)
    assert main(["draw", "views", xyz, *c]) == 0
    assert name in capsys.readouterr().out
    assert main(["draw", "render", str(tmp_path / "m.png"), "--width", "160", "--height", "120", "--pitch", "80",
                 *c]) == 0
    assert (tmp_path / "m.png").exists()
    clicks = [f"{name}:{u},{cam.height / 2}" for u in (cam.width * 0.3, cam.width * 0.7)]
    assert main(["draw", "add", "YOL", "--px", clicks[0], "--px", clicks[1], "--snap-px", "0", "--attr", "ad=Cadde",
                 *c]) == 0
    road = project.vectors().layer("YOL").features[0]
    assert road.has_z and road.props["ad"] == "Cadde" and len(road.coords) == 2
    p1, p2 = f"{E0 + 20},{N0 + 5},0", f"{E0 + 26},{N0 + 5},0"
    assert main(["draw", "rect", "PARSEL", p1, p2, "--width", "4", "--height", "dtm", *c]) == 0
    parcel = project.vectors().layer("PARSEL").features[0].parts[0]
    assert parcel[2, :2] == pytest.approx([E0 + 26, N0 + 9])
    assert main(["draw", "template", "--lang", "en", *c]) == 0
    assert "BUILDING" in project.vectors().names()
    out = project.export_vectors(tmp_path / "cad.dxf", ["BINA", "YOL", "PARSEL"])
    (dxf,) = read_vector(out)
    assert {f.props["layer"] for f in dxf.features} == {"BINA", "YOL", "PARSEL"}
    roof = next(f for f in dxf.features if f.props["layer"] == "BINA")
    assert np.ptp(np.asarray(roof.parts[0])[:, 2]) > 0  # 3D polyline: each corner keeps its height


def test_draw_page(survey, tmp_path_factory, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))  # no display in CI
    qt = pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtGui import QKeyEvent

    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path_factory.mktemp("qsettings")))
    app = qt.QApplication.instance() or qt.QApplication([])
    from topolux.gui import i18n, theme
    from topolux.gui.draw_page import DrawPage

    i18n.set_language("en")
    theme.apply(app, "dark")
    root, scene, project, ctx = survey
    page = DrawPage()
    page.resize(1100, 700)
    page.show()
    app.processEvents()
    page.set_outputs(project.outputs(), active=True, project=project)
    app.processEvents()
    c = page.canvas
    assert c.index is not None and c.index.n_faces > 1000 and page.rays is not None
    c._render()
    assert c.image is not None and not c.image.isNull()
    page.add_template()
    page.layer.setCurrentIndex(page.layer.findData("BUILDING"))
    n0 = len(project.vectors().layer("BUILDING").features)
    w, h = c.width(), c.height()
    page._canvas_click(0.45 * w, 0.45 * h)
    assert len(page.points) == 1 and page.photos.count() >= 2 and page.photo_name is not None
    v = page._views[0]
    page._photo_click(v.u + 40, v.v)  # the next corner placed in the best photo
    assert len(page.points) == 2
    page._canvas_click(0.55 * w, 0.6 * h)
    page.square.setChecked(True)
    page.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Return, Qt.NoModifier))
    lay = project.vectors().layer("BUILDING")
    assert len(lay.features) == n0 + 1 and lay.features[-1].has_z and not page.points
    assert any(len(o[0]) >= 3 for o in c.overlays)
    # rectangle: an edge and a point on the other side
    page.tool.setCurrentIndex(page.tool.findData("rect"))
    for x, y in ((0.4, 0.4), (0.6, 0.4), (0.6, 0.55)):
        page._canvas_click(x * w, y * h)
    assert len(project.vectors().layer("BUILDING").features) == n0 + 2
    # undo and cancel
    page._canvas_click(0.5 * w, 0.5 * h)
    page.undo()
    assert not page.points
    page._canvas_click(0.5 * w, 0.5 * h)
    page.cancel()
    assert not page.points and not page.undo_btn.isEnabled()
    # orbit and zoom keep the view usable
    yaw = c.view.yaw
    c.view.orbit(30, -10)
    c.view.zoom(0.7)
    c._render()
    assert c.view.yaw != yaw and c.image is not None
    page.region.setCurrentIndex(page.region.findData("view"))
    page.load_mesh()
    assert page.canvas.index.n_faces > 0
    page.close()


def _town_candidates(project):
    """Candidates of the synthetic eaved town (test_extract), moved into the survey's coordinates."""
    from test_extract import make
    from topolux.extract import find

    dsm, dtm, P, C = make(res=0.2, seed=4)
    shift = np.array([E0, N0, 0.0])
    found = find(dsm, dtm, P, C)
    for c in found:
        c.ring = c.ring + shift
        c.faces = [(k, r + shift) for k, r in c.faces]
    return project.building_candidates().merge(found)


def test_extract_on_the_project(survey, tmp_path, capsys):
    from topolux.cli import main

    root, scene, project, ctx = survey
    # the survey is bare terrain: no building stands 2.5 m above the DTM
    assert project.extract_buildings() == []
    assert project.extract_buildings((E0 + 5, N0 + 5, E0 + 25, N0 + 25), min_height=2.5) == []
    with pytest.raises(ValueError):
        project.extract_buildings("everything")
    added = _town_candidates(project)
    assert len(added) == 3
    ids = [c.id for c in added]
    names = {n.lower() for n in project.vectors().names()}
    n0 = len(project.vectors().layer("BUILDING").features) if "building" in names else 0
    feats = project.accept_buildings([ids[0]])
    lay = project.vectors().layer("BUILDING")
    assert len(feats) == 1 and feats[0] in lay.features and feats[0].has_z
    assert feats[0].props["height_m"] > 5 and feats[0].props["candidate"] == ids[0]
    assert project.accept_buildings([ids[0]]) == []  # already accepted
    c = ["-c", str(root)]
    capsys.readouterr()
    assert main(["extract", "reject", str(ids[1]), *c]) == 0
    assert main(["extract", "list", *c]) == 0
    out = capsys.readouterr().out
    assert "accepted" in out and "rejected" in out and "pending" in out
    assert main(["extract", "accept", "--min-score", "0.5", *c]) == 0
    assert project.building_candidates().get(ids[2]).status == "accepted"
    assert len(project.vectors().layer("BUILDING").features) == n0 + 2
    assert main(["extract", "export", str(tmp_path / "lod2.json"), *c]) == 0
    cj = json.loads((tmp_path / "lod2.json").read_text())
    assert len(cj["CityObjects"]) == 2 and cj["metadata"]["referenceSystem"].endswith("/32635")
    assert main(["extract", "export", str(tmp_path / "lod2.dxf"), "--status", "all", *c]) == 0
    assert (tmp_path / "lod2.dxf").stat().st_size > 1000
    assert main(["extract", "buildings", *c]) == 0  # nothing new on bare ground; decided ones stay
    assert "0 new building candidates" in capsys.readouterr().out
    assert len(project.building_candidates()) == 3


def test_building_candidates_page(survey, tmp_path_factory, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    qt = pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from PySide6.QtCore import QSettings

    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path_factory.mktemp("qsettings")))
    app = qt.QApplication.instance() or qt.QApplication([])
    from topolux.gui import i18n, theme
    from topolux.gui.draw_page import DrawPage

    i18n.set_language("tr")
    theme.apply(app, "dark")
    root, scene, project, ctx = survey
    store = project.building_candidates()
    for c in list(store):
        store.items.remove(c)
    store.save()
    assert len(_town_candidates(project)) == 3
    page = DrawPage()
    page.resize(1100, 700)
    page.show()
    page.set_outputs(project.outputs(), active=False, project=project)
    app.processEvents()
    assert page.cands.count() == 3 and "bekliyor" in page.cands.item(0).text()
    assert "Yükseklik" in page.cand_text.text() and "Saçak payı" in page.cand_text.text()
    n0 = sum(1 for o in page.canvas.overlays if o[2] == "#ffffff")
    assert n0 >= 2  # the chosen candidate: footprint and roof faces
    page.cands.setCurrentRow(1)
    page.reject_candidate()
    assert sum(c.status == "rejected" for c in project.building_candidates()) == 1
    page.min_score.setValue(0.5)
    page.accept_all()
    assert sum(c.status == "accepted" for c in project.building_candidates()) == 2
    assert "BUILDING" in project.vectors().names() or "BINA" in project.vectors().names()
    out = page.export_buildings(str(tmp_path_factory.mktemp("lod2") / "b.obj"))
    assert out is not None and out.exists()
    page.find_buildings()  # bare ground: nothing new
    assert page.cands.count() == 3
    i18n.set_language("en")
    page.close()


def test_same_products_under_the_smallest_memory_budget(survey, tmp_path):
    """Every step sizes its work from [compute] max_memory_gb: a tiny budget changes how, not what."""
    root, scene, _, ctx = survey
    import shutil

    small = tmp_path / "small"
    shutil.copytree(root, small, ignore=shutil.ignore_patterns("out"))
    text = (root / "topolux.toml").read_text()
    text = text.replace("threads = 2", 'threads = 2\nmax_memory_gb = 0.01\nsplit = "off"')
    (small / "topolux.toml").write_text(text)
    got = topolux.Project(small).run()
    for key in ("dsm", "dtm"):
        a, _ = read_geotiff(ctx.artifacts[key])
        b, _ = read_geotiff(got.artifacts[key])
        assert np.allclose(a, b, equal_nan=True, atol=1e-4), key
    a, _ = read_geotiff(ctx.artifacts["ortho"])
    b, _ = read_geotiff(got.artifacts["ortho"])
    assert np.mean(np.abs(a.astype(int) - b.astype(int)) > 2) < 0.01
    _, _, c1 = read_las(ctx.artifacts["classified_las"], with_classification=True)
    _, _, c2 = read_las(got.artifacts["classified_las"], with_classification=True)
    assert np.array_equal(np.bincount(c1, minlength=8), np.bincount(c2, minlength=8))


def test_glb_and_3d_tiles(survey):
    from test_tiles3d import tile_parts, walk
    from topolux.export.gltf import accessor_array, from_y_up, read_glb

    root, scene, project, ctx = survey
    m = ctx.metrics["tiles3d"]
    assert m["glb"]["faces"] == ctx.metrics["mesh"]["faces"]
    assert m["mesh"]["faces"] == ctx.metrics["mesh"]["faces"] and m["cloud"]["points"] > 0
    out = ctx.artifacts["tiles3d"].parent
    # the GLB: y up around an origin given in true coordinates
    doc, binary = read_glb(out / "mesh.glb")
    origin = np.array(doc["asset"]["extras"]["origin"])
    assert doc["asset"]["extras"]["crs"] == CRS
    pts = np.concatenate([from_y_up(accessor_array(doc, binary, p["attributes"]["POSITION"])) + origin
                          for p in doc["meshes"][0]["primitives"]]) - [E0, N0, 0.0]
    inner = (pts[:, 0] > 2) & (pts[:, 0] < 26) & (pts[:, 1] > 2) & (pts[:, 1] < 26)
    assert inner.sum() > 1000
    assert np.median(np.abs(pts[inner, 2] - terrain(pts[inner, 0], pts[inner, 1]))) < 0.1
    # the mesh tiles: back on the terrain, through latitude, longitude and ECEF
    ts = json.loads((out / "mesh" / "tileset.json").read_text())
    for node, _ in walk(ts["root"]):
        if node.get("children"):
            continue
        for xyz, *_ in tile_parts(out / "mesh", node["content"]["uri"], ts["root"]["transform"], CRS):
            v = xyz - [E0, N0, 0.0]
            inner = (v[:, 0] > 2) & (v[:, 0] < 26) & (v[:, 1] > 2) & (v[:, 1] < 26)
            if inner.sum() > 20:
                assert np.median(np.abs(v[inner, 2] - terrain(v[inner, 0], v[inner, 1]))) < 0.1
    # the point tiles: the same points as the cloud they came from
    cloud = ctx.artifacts["classified_las" if "classified_las" in ctx.artifacts else "dense_las"]
    assert m["cloud"]["source"] == cloud.name
    xyz, _ = read_las(cloud)
    ts = json.loads((out / "cloud" / "tileset.json").read_text())
    got = np.concatenate([p for node, _ in walk(ts["root"]) if "content" in node
                          for p, *_ in tile_parts(out / "cloud", node["content"]["uri"], ts["root"]["transform"], CRS)])
    assert len(got) == len(xyz)
    key = np.round((xyz - xyz.min(axis=0)) * 1000).astype(np.int64)  # the LAS file stores millimetres
    gkey = np.round((got - xyz.min(axis=0)) * 1000).astype(np.int64)
    span = key.max(axis=0) + 10
    assert np.isin(gkey @ [span[1] * span[2], span[2], 1], key @ [span[1] * span[2], span[2], 1]).mean() > 0.999

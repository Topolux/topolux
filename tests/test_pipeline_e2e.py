"""End-to-end run on a synthetic survey with a fake SfM engine."""

import json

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

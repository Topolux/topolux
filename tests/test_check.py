"""Photo check: blur, exposure, copies, metadata and overlap on the synthetic sample."""

import json
import math
import shutil

import cv2
import numpy as np
import pytest
from PIL import Image
from topolux.check import CheckOptions, CheckResult, check_images
from topolux.check import footprint as fp
from topolux.check.exclude import set_excluded_text
from topolux.check.pixels import edge_sharpness, match_shift, pair_energies
from topolux.core.config import Config, load_config
from topolux.sample import SampleSpec, make_sample

SPEC = dict(nx=4, ny=6, width=800, height=600, focal_px=933.0, buildings=3)


def _app_segments(data: bytes):
    """APPn segments of a JPEG (after SOI up to the first other marker) and the rest of the file."""
    i = 2
    while data[i] == 0xFF and 0xE0 <= data[i + 1] <= 0xEF:
        i += 2 + int.from_bytes(data[i + 2:i + 4], "big")
    return data[2:i], data[i:]


def rewrite(path, fn):
    """Change the pixels of a JPEG and keep its EXIF and XMP as they were."""
    orig = path.read_bytes()
    img = cv2.imdecode(np.frombuffer(orig, np.uint8), cv2.IMREAD_COLOR)
    ok, enc = cv2.imencode(".jpg", fn(img), [cv2.IMWRITE_JPEG_QUALITY, 92])
    assert ok
    path.write_bytes(b"\xff\xd8" + _app_segments(orig)[0] + _app_segments(enc.tobytes())[1])


def motion_blur(img, length, angle_deg):
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1
    m = cv2.getRotationMatrix2D(((length - 1) / 2, (length - 1) / 2), angle_deg, 1)
    k = cv2.warpAffine(k, m, (length, length))
    return cv2.filter2D(img, -1, k / k.sum())


def strip_gps(path):
    with Image.open(path) as im:
        exif = im.getexif()
        del exif[0x8825]
        xmp = im.info.get("xmp")
        im.load()
        im.save(path, quality=95, exif=exif.tobytes(), xmp=xmp)


@pytest.fixture(scope="module")
def survey(tmp_path_factory):
    root = tmp_path_factory.mktemp("check")
    s = make_sample(root / "clean", SampleSpec(**SPEC), threads=2)
    return root, s


@pytest.fixture(scope="module")
def damaged(survey):
    """A copy of the sample with known problems."""
    root, s = survey
    img = root / "damaged"
    shutil.copytree(root / "clean" / "images", img)
    n = s.names
    rewrite(img / n[8], lambda a: cv2.GaussianBlur(a, (0, 0), 2.0))
    rewrite(img / n[14], lambda a: motion_blur(a, 7, 0))  # along the image x axis = along the flight line
    rewrite(img / n[3], lambda a: cv2.convertScaleAbs(a, alpha=1.0, beta=170))
    rewrite(img / n[20], lambda a: cv2.convertScaleAbs(a, alpha=0.4, beta=0))
    shutil.copy(img / n[10], img / ("copy_" + n[10]))
    strip_gps(img / n[16])
    (img / n[2]).unlink()  # a gap in the first line
    expected = {
        n[8]: {"blur"}, n[14]: {"blur"}, n[3]: {"overexposed"}, n[20]: {"exposure_shift"},
        "copy_" + n[10]: {"duplicate"}, n[16]: {"no_gps"},
        n[1]: {"low_forward"},  # its next photo is missing
    }
    return img, expected


def _run(folder, **kw):
    paths = sorted(p for p in folder.iterdir() if p.suffix.upper() == ".JPG")
    return check_images(paths, folder, CheckOptions(threads=2, **kw))


def test_clean_sample_has_no_warnings(survey):
    root, s = survey
    r = _run(root / "clean" / "images")
    assert [p.name for p in r.photos if p.issues] == [], [(p.name, [i.text() for i in p.issues]) for p in r.photos]
    sm = r.summary
    assert sm["photos"] == len(s.names) and sm["flagged"] == 0 and sm["lines"] == SPEC["nx"]
    assert abs(sm["forward_overlap"] - 0.75) < 0.03
    assert abs(sm["side_overlap"] - 0.65) < 0.04
    assert sm["gsd_m"] == pytest.approx(60.0 / SPEC["focal_px"], rel=0.02)
    assert sm["gaps_m2"] == 0 and not r.notes
    assert min(p.sharpness for p in r.photos) > 0.65


def test_damaged_photos_are_found(damaged):
    folder, expected = damaged
    r = _run(folder)
    found = {p.name: {i.kind for i in p.issues if i.severity == "warning"} for p in r.photos}
    found = {k: v for k, v in found.items() if v}
    for name, kinds in expected.items():
        assert kinds <= found.get(name, set()), (name, found.get(name))
    # a photo without GPS gets no footprint, so its neighbours may miss one: nothing else is flagged
    extra = {k: v for k, v in found.items() if k not in expected and v - {"low_forward"}}
    assert not extra, extra
    blurred = {p.name: p.sharpness for p in r.photos if p.name in (*expected,) and p.sharpness is not None}
    assert all(v > 0 for v in blurred.values())
    texts = [i.text() for p in r.photos for i in p.issues]
    assert any(t.startswith("Blurred:") for t in texts) and any("Same file as" in t for t in texts)


def test_excluded_photos_and_cache(damaged, tmp_path):
    folder, expected = damaged
    paths = sorted(p for p in folder.iterdir() if p.suffix.upper() == ".JPG")
    cache = tmp_path / "pixels.json"
    a = check_images(paths, folder, CheckOptions(threads=2), excluded=["copy_DJI_0011.JPG"], cache_path=cache)
    assert cache.exists() and len(json.loads(cache.read_text())["photos"]) == len(paths)
    b = check_images(paths, folder, CheckOptions(threads=2), cache_path=cache)  # from the cache
    assert [p.sharpness for p in a.photos] == [p.sharpness for p in b.photos]
    left = [p for p in a.photos if p.excluded]
    assert [p.name for p in left] == ["copy_DJI_0011.JPG"]
    d = a.to_dict()
    back = CheckResult.load(a.save(tmp_path / "check.json"))
    assert back.flagged() == a.flagged() and d["summary"]["excluded"] == 1


def test_coverage_gap_and_map():
    # eight photos in a ring around an empty middle
    sq = [np.array([[x, y], [x + 10, y], [x + 10, y + 10], [x, y + 10]], float)
          for x in (0, 10, 20) for y in (0, 10, 20) if (x, y) != (10, 10)]
    count, origin, cell = fp.coverage_grid(sq, 0.5)
    holes = fp.holes(count)
    assert holes.any()
    area = holes.sum() * cell * cell
    assert 60.0 < area < 140.0
    # the border is never a hole
    assert not holes[0].any() and not holes[:, 0].any()
    r = CheckResult([], coverage=count, origin=origin, cell=cell, centers=np.array([[5.0, 5.0]]))
    rgba = r.coverage_rgba()
    assert rgba.shape == count.shape + (4,) and (rgba[..., 3] > 0).any()


def test_footprint_and_overlap():
    p = fp.footprint(np.array([0.0, 0.0]), 50.0, 800, 600, 1000.0, 0.0, -90.0, 0.0)
    w = np.ptp(p[:, 0])
    h = np.ptp(p[:, 1])
    assert w == pytest.approx(800 * 50 / 1000, rel=1e-3) and h == pytest.approx(600 * 50 / 1000, rel=1e-3)
    q = fp.footprint(np.array([0.0, 0.0]), 50.0, 800, 600, 1000.0, 90.0, -90.0, 0.0)  # facing east
    assert np.ptp(q[:, 0]) == pytest.approx(h, rel=1e-3)
    moved = p + np.array([w / 2, 0.0])
    assert fp.overlap_fraction(p, moved) == pytest.approx(0.5, abs=1e-6)
    assert fp.overlap_fraction(p, p + np.array([10 * w, 0])) == 0.0
    assert fp.polygon_area(p) == pytest.approx(w * h, rel=1e-6)
    # a camera looking at the horizon covers no bounded ground
    assert fp.footprint(np.array([0.0, 0.0]), 50.0, 800, 600, 1000.0, 0.0, 0.0, 0.0) is None


def test_flight_lines_serpentine():
    pts = []
    for line in range(3):
        xs = np.arange(6) * 10.0
        for x in (xs if line % 2 == 0 else xs[::-1]):
            pts.append((x, line * 25.0))
    lines = fp.flight_lines(np.array(pts))
    assert len(set(lines)) == 3
    assert list(lines[:6]) == [lines[0]] * 6 and list(lines[6:12]) == [lines[6]] * 6


def _texture(seed=3, shape=(600, 800)):
    rng = np.random.default_rng(seed)
    g = (rng.random((shape[0] // 2, shape[1] // 2)) > 0.5).astype(np.uint8) * 200 + 20
    return cv2.GaussianBlur(cv2.resize(g, shape[::-1], interpolation=cv2.INTER_NEAREST), (0, 0), 0.7)


def test_pairs_find_the_shift_and_blur():
    world = _texture(shape=(700, 1000))
    a, b = world[50:650, 0:800], world[30:630, 150:950]  # b[y, x] shows a[y - 20, x + 150]
    sx, sy, score = match_shift(a, b, (150, -20))
    assert abs(sx - 150) <= 1 and abs(sy + 20) <= 1 and score > 0.9
    assert match_shift(a, b) is not None  # also found without a guess
    same = pair_energies(a, b, (150, -20))
    r = np.sqrt(np.array(same["a"]) / np.array(same["b"]))
    assert np.all(np.abs(r - 1) < 0.1)
    soft = pair_energies(a, cv2.GaussianBlur(b, (0, 0), 1.5), (150, -20))
    assert np.all(np.sqrt(np.array(soft["b"]) / np.array(soft["a"])) < 0.5)
    streak = pair_energies(a, motion_blur(b, 7, 0), (150, -20))
    r = np.sqrt(np.array(streak["b"]) / np.array(streak["a"]))
    assert r[0] < 0.5 and r[2] > 0.8  # smeared along x, still sharp along y
    dark = pair_energies(a, (b * 0.4).astype(np.uint8), (150, -20))  # a darker exposure is not blur
    assert np.all(np.sqrt(np.array(dark["b"]) / np.array(dark["a"])) > 0.85)
    assert pair_energies(a, _texture(seed=9), None) is None  # different ground: no match
    assert edge_sharpness(np.full((600, 800), 128, np.uint8)) is None


def test_exclude_text_keeps_the_file():
    text = '# my survey\n[project]\nname = "x"  # keep me\nimages = "images"\n\n[dsm]\nresolution = 0.05\n'
    out = set_excluded_text(text, ["b.JPG", "a.JPG"])
    assert "# keep me" in out and "# my survey" in out and 'exclude = ["a.JPG", "b.JPG"]' in out
    assert out.index("exclude") < out.index("[dsm]")
    out2 = set_excluded_text(out, [f"{k}.JPG" for k in range(5)])
    assert out2.count("exclude") == 1 and '"4.JPG",' in out2
    assert "exclude = []" in set_excluded_text(out2, [])
    assert set_excluded_text("", ["a"]).startswith("[project]")


def test_exclude_config_and_import(tmp_path):
    from topolux.stages.importer import project_images

    img = tmp_path / "images"
    img.mkdir()
    for n in ("a.jpg", "b.jpg", "c.jpg"):
        Image.new("RGB", (8, 8)).save(img / n)
    cfg = Config.model_validate({"project": {"images": str(img), "exclude": ["b.jpg"]}})
    cfg.base_dir = tmp_path
    assert [p.name for p in project_images(cfg)] == ["a.jpg", "c.jpg"]
    assert [p.name for p in project_images(cfg, keep_excluded=True)] == ["a.jpg", "b.jpg", "c.jpg"]
    # leaving photos out does not change the settings fingerprint of the stages
    plain = Config.model_validate({"project": {"images": str(img)}})
    assert cfg.section("project") == plain.section("project")


def test_project_check_and_cli(survey, damaged, tmp_path, capsys):
    import topolux
    from topolux.cli import main as cli_main

    root, s = survey
    folder, expected = damaged
    proj = tmp_path / "p"
    shutil.copytree(root / "clean", proj, ignore=shutil.ignore_patterns("images"))
    shutil.copytree(folder, proj / "images")
    assert cli_main(["-q", "check", "-c", str(proj)]) == 0
    out = capsys.readouterr().out
    assert "Blurred:" in out and "overlap" in out and "Same file as" in out
    assert (proj / "topolux_out" / "check" / "check.json").exists()
    assert cli_main(["-q", "check", "-c", str(proj), "--exclude"]) == 0
    cfg = load_config(proj / "topolux.toml")
    assert set(expected) <= set(cfg.project.exclude)
    p = topolux.Project(proj)
    r = p.check()
    assert {q.name for q in r.photos if q.excluded} == set(cfg.project.exclude)
    assert p.exclude([], add=False) == [] and load_config(proj / "topolux.toml").project.exclude == []


def test_gsd_from_setting_without_xmp(tmp_path, survey):
    root, s = survey
    folder = tmp_path / "noxmp"
    folder.mkdir()
    for n in s.names:
        with Image.open(root / "clean" / "images" / n) as im:
            im.load()
            im.save(folder / n, quality=95, exif=im.getexif().tobytes())  # no XMP: no height, no gimbal
    r = _run(folder)
    assert any(n.kind == "no_height" for n in r.notes) and r.summary.get("forward_overlap") is None
    r = _run(folder, flight_height=60.0)
    # without gimbal angles the image top is taken to point along the flight line; the sample
    # flies with the image side along the line, so forward and side swap but both are estimated
    assert not r.notes and 0.5 < r.summary["forward_overlap"] < 0.9 and 0.5 < r.summary["side_overlap"] < 0.9
    assert r.summary["height_from"] == "setting" and math.isfinite(r.summary["gsd_m"])

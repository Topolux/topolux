"""Close-range (terrestrial) module: mode defaults, video, phone formats, pairing, masks, scale, mesh."""

from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from topolux.core.config import Config, closerange_config_toml, dump_config, load_config
from topolux.core.model import (
    Camera,
    ControlObservation,
    ImageRecord,
    Observations,
    Pose,
    PositionPrior,
    Reconstruction,
)

DATA = Path(__file__).parent / "data"


# --- mode ---------------------------------------------------------------------------------------------------------


def test_closerange_defaults_and_dump(tmp_path):
    cfg = Config.model_validate({"project": {"mode": "closerange"}})
    assert not cfg.dsm.enabled and not cfg.ortho.enabled and not cfg.dtm.enabled
    assert cfg.mesh.backend == "poisson" and cfg.sfm.pairing == "auto" and cfg.video.scan
    assert Config().video.scan is False and Config().mesh.backend == "auto"
    # the user's own keys win over the mode defaults
    cfg2 = Config.model_validate({"project": {"mode": "closerange"}, "dsm": {"enabled": True}})
    assert cfg2.dsm.enabled and not cfg2.ortho.enabled
    p = tmp_path / "t.toml"
    p.write_text(dump_config(cfg2))
    assert load_config(p).model_dump() == cfg2.model_dump()


def test_closerange_starter_config(tmp_path):
    (tmp_path / "topolux.toml").write_text(closerange_config_toml(videos=["clip.mov"], masks="masks"))
    cfg = load_config(tmp_path / "topolux.toml")
    assert cfg.project.mode == "closerange" and cfg.video.files == [Path("clip.mov")]
    assert cfg.project.masks == Path("masks") and cfg.georef.positions == "auto"


# --- video --------------------------------------------------------------------------------------------------------


def _pan_video(path: Path, frames: int = 150, step: int = 3, size=(320, 180), fps: int = 30) -> Path:
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(3)
    w, h = size
    base = rng.integers(0, 255, (h // 4 + 1, (w + frames * step) // 4 + 2, 3), np.uint8)
    big = np.asarray(Image.fromarray(base).resize((base.shape[1] * 4, base.shape[0] * 4), Image.BILINEAR))
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not vw.isOpened():
        pytest.skip("OpenCV cannot write mp4v video here")
    for k in range(frames):
        vw.write(np.ascontiguousarray(big[:h, k * step:k * step + w]))
    vw.release()
    return path


def test_video_keyframes(tmp_path):
    from topolux.closerange.video import extract_keyframes, probe
    from topolux.core.config import VideoSection
    from topolux.io.exif import read_image_meta

    v = _pan_video(tmp_path / "pan.mp4")
    info = probe(v)
    assert (info.width, info.height) == (320, 180) and info.fps == pytest.approx(30, abs=0.1)
    r = extract_keyframes(v, tmp_path / "frames", VideoSection(advance=0.2))
    # 450 px of motion at 64 px (0.2 of the width) per key frame: about 7 frames
    assert 5 <= len(r.files) <= 11
    assert r.times == sorted(r.times) and r.focal_source == "default"
    m = read_image_meta(r.files[0])
    assert (m.width, m.height) == (320, 180) and m.focal_35mm == 28.0 and m.make == "video"
    r2 = extract_keyframes(v, tmp_path / "frames", VideoSection(advance=0.2, focal_35mm=24, max_frames=3))
    assert len(r2.files) == 3 and len(list((tmp_path / "frames").glob("*.jpg"))) == 3
    assert read_image_meta(r2.files[0]).focal_35mm == 24.0


def test_keyframes_skip_blurred_frames():
    from topolux.closerange.video import select_keyframes

    rng = np.random.default_rng(0)
    tex = rng.random((120, 1200)).astype(np.float32) * 255
    blurred = set(range(5, 40, 3))
    samples = []
    for k in range(40):
        g = tex[:, k * 10:k * 10 + 160].copy()
        if k in blurred:
            g = (g + np.roll(g, 1, 1) + np.roll(g, 2, 1) + np.roll(g, 3, 1) + np.roll(g, 4, 1)) / 5
        samples.append((k, g.astype(np.uint8)))
    keys = select_keyframes(samples, advance=0.2)
    assert len(keys) >= 8
    assert not set(keys[1:]) & blurred


def _box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), kind) + payload


def test_mp4_tags(tmp_path):
    from topolux.closerange.mp4meta import parse_iso6709, read_tags

    keys = [b"com.apple.quicktime.make", b"com.apple.quicktime.model",
            b"com.apple.quicktime.location.ISO6709", b"com.apple.quicktime.camera.focal_length.35mm_equivalent"]
    vals = [b"Apple", b"iPhone 15", b"+41.0082+028.9784+045.000/", b"26"]
    kbox = _box(b"keys", struct.pack(">II", 0, len(keys)) + b"".join(
        struct.pack(">I4s", 8 + len(k), b"mdta") + k for k in keys))
    items = b"".join(_box(struct.pack(">I", i + 1), _box(b"data", struct.pack(">II", 1, 0) + v))
                     for i, v in enumerate(vals))
    meta = _box(b"meta", _box(b"hdlr", b"\0" * 8 + b"mdta" + b"\0" * 13) + kbox + _box(b"ilst", items))
    udta = _box(b"udta", _box(b"\xa9xyz", struct.pack(">HH", 18, 0) + b"+10.0000+020.0000/"))
    path = tmp_path / "clip.mov"
    path.write_bytes(_box(b"ftyp", b"qt  \0\0\0\0") + _box(b"mdat", b"\0" * 100) + _box(b"moov", meta + udta))
    tags = read_tags(path)
    assert tags["com.apple.quicktime.model"] == "iPhone 15" and tags["location"] == "+10.0000+020.0000/"
    assert parse_iso6709(tags["com.apple.quicktime.location.iso6709"]) == (41.0082, 28.9784, 45.0)
    assert parse_iso6709("+91.0+020.0/") is None and read_tags(tmp_path / "missing.mov") == {}


# --- phone photos -------------------------------------------------------------------------------------------------


def test_heic_conversion(tmp_path):
    pytest.importorskip("pi_heif")
    from topolux.io import formats
    from topolux.io.exif import read_image_meta

    dst = formats.convert_to_jpeg(DATA / "phone.heic", tmp_path / "phone.jpg")
    m = read_image_meta(dst)
    # stored 64 x 48 with orientation 6: the copy is upright and says so
    assert (m.width, m.height) == (48, 64) and Image.open(dst).getexif().get(0x0112) == 1
    assert m.make == "Apple" and m.model == "iPhone 15 Pro" and m.focal_35mm == 24.0
    assert m.lat == pytest.approx(41.0082, abs=1e-6) and m.lon == pytest.approx(28.9784, abs=1e-6)


def test_drop_duplicates():
    from topolux.io.formats import drop_duplicates

    ps = [Path("a/IMG_1.JPG"), Path("a/IMG_1.DNG"), Path("a/IMG_2.HEIC"), Path("a/IMG_2.dng"), Path("b/IMG_1.dng")]
    assert drop_duplicates(ps) == [Path("a/IMG_1.JPG"), Path("a/IMG_2.HEIC"), Path("b/IMG_1.dng")]


def test_import_mixed_phone_folder(tmp_path):
    pytest.importorskip("pi_heif")
    import topolux
    from topolux.stages._util import image_root

    img = tmp_path / "images"
    img.mkdir()
    rng = np.random.default_rng(1)
    for k in range(3):
        Image.fromarray(rng.integers(0, 255, (60, 80, 3), np.uint8)).save(img / f"IMG_{k}.JPG")
    (img / "IMG_0.DNG").write_bytes(b"not decoded: the JPEG of the same shot wins")
    shutil.copy(DATA / "phone.heic", img / "IMG_5.HEIC")
    (img / "IMG_5.MOV").write_bytes(b"live photo clip, skipped")
    _pan_video(img / "walk.mp4", frames=90)
    (tmp_path / "topolux.toml").write_text('[project]\nmode = "closerange"\nimages = "images"\nworkdir = "out"\n')
    project = topolux.Project(tmp_path)
    ctx = project.run(["import"])
    names = sorted(r["name"] for r in json.loads(ctx.artifacts["images"].read_text())["images"])
    assert "IMG_5.jpg" in names and "IMG_0.JPG" in names and not any(n.endswith(".DNG") for n in names)
    frames = [n for n in names if n.startswith("video_walk/")]
    assert len(frames) >= 3 and not any("IMG_5" in n and "video" in n for n in names)
    root = image_root(project.config)
    assert root == project.config.workdir / "import" / "sfm_images"
    assert all((root / n).is_file() for n in names)
    assert ctx.metrics["import"]["converted"] == 1


# --- pairing ------------------------------------------------------------------------------------------------------


def test_retrieval_and_video_pairs(tmp_path):
    from topolux.core.config import SfmSection
    from topolux.sfm.colmap import choose_pairs
    from topolux.sfm.pairs import group_sequential_pairs, retrieval_pairs

    rng = np.random.default_rng(0)
    centres = rng.normal(size=(3, 16))
    desc = np.repeat(centres, 4, 0) + rng.normal(0, 0.05, (12, 16))
    desc /= np.linalg.norm(desc, axis=1, keepdims=True)
    p = retrieval_pairs(desc, 3)
    assert all(a // 4 == b // 4 for a, b in p)  # neighbours come from the same cluster
    g = group_sequential_pairs(["video_a"] * 4 + [""] * 2 + ["video_b"] * 3, 2)
    assert {tuple(x) for x in g} == {(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (6, 7), (6, 8), (7, 8)}
    ims = []
    for k in range(12):
        Image.fromarray(rng.integers(0, 255, (40, 40, 3), np.uint8)).save(tmp_path / f"{k}.jpg")
        ims.append(ImageRecord(k + 1, f"{k}.jpg", f"{k}.jpg", 1, 40, 40))
    pairs, used = choose_pairs(ims, tmp_path, SfmSection(pairing="auto"))
    assert used == "exhaustive" and len(pairs) == 66
    pairs, used = choose_pairs(ims, tmp_path, SfmSection(pairing="sequential", sequential_overlap=2,
                                                         retrieval_neighbors=12))
    assert used == "sequential+loops" and len(pairs) > 21


# --- synthetic close-range model ----------------------------------------------------------------------------------

BROWN = np.array([300.0, 300.0, 160.0, 120.0, 0, 0, 0, 0, 0, 0, 0, 0])


def _look_at(C, target):
    z = target - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def _ring_model(scale=0.37, n_cam=10):
    """Cameras around targets near the origin, in an SfM frame (scaled, rotated, shifted)."""
    from topolux.core.camera import project

    true = {"A": np.array([0.0, 0.0, 0.0]), "B": np.array([1.0, 0.0, 0.0]), "C": np.array([0.0, 0.8, 0.0]),
            "D": np.array([1.0, 0.8, 0.3]), "E": np.array([0.5, 0.4, 0.6])}
    a = 0.6
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(0.4), -np.sin(0.4)], [0, np.sin(0.4), np.cos(0.4)]])
    Rm, tm = Rx @ Rz, np.array([3.0, -1.0, 2.0])
    to_model = lambda X: scale * (np.asarray(X) @ Rm.T) + tm  # noqa: E731
    recon = Reconstruction(cameras={1: Camera(1, "OPENCV", 320, 240, BROWN[:8], "phone")})
    obs = []
    for k in range(n_cam):
        ang = 2 * np.pi * k / n_cam
        Cw = np.array([0.5 + 3 * np.cos(ang), 0.4 + 3 * np.sin(ang), 1.2])
        Rw = _look_at(Cw, np.array([0.5, 0.4, 0.2]))
        R = Rw @ Rm.T  # same camera in the model frame
        C = to_model(Cw)
        iid = k + 1
        recon.images[iid] = ImageRecord(iid, f"P{k}.jpg", f"P{k}.jpg", 1, 320, 240)
        recon.poses[iid] = Pose(R, -R @ C)
        recon.observations[iid] = Observations(np.zeros((0, 2)), np.zeros(0, np.int64))
        for name, X in true.items():
            uv, d = project(to_model(X)[None], R, -R @ C, BROWN)
            if d[0] > 0:
                obs.append(ControlObservation(name, f"P{k}.jpg", (float(uv[0, 0]), float(uv[0, 1]))))
    recon.points = np.zeros((0, 3))
    return recon, obs, true, to_model


def test_local_frame_scale_axes_and_outlier():
    from topolux.closerange.frame import local_frame

    recon, obs, true, _ = _ring_model()
    dist = [{"a": "A", "b": "B", "length": 1.0, "sigma": 0.001},
            {"a": "A", "b": "C", "length": 0.8, "sigma": 0.001},
            {"a": "B", "b": "C", "length": 1.5, "sigma": 0.001},  # wrong bar: true 1.2806
            {"a": "A", "b": "D", "length": float(np.linalg.norm(true["D"])), "check": True}]
    lf = local_frame(recon, obs, dist, origin="A", x_axis="B", plane="C")
    rows = {(r["a"], r["b"]): r for r in lf.report["distances"]}
    assert rows[("B", "C")].get("dropped") == "outlier" and rows[("A", "B")]["used"]
    assert abs(rows[("A", "D")]["error"]) < 1e-4
    pts = lf.report["points"]
    for n in "ABCDE":
        assert np.allclose(pts[n], true[n], atol=1e-4), n


def test_positions_policy():
    pytest.importorskip("pyproj")
    from topolux.georef.solve import positions_usable

    recon, _, _, _ = _ring_model()
    lat0, lon0 = 41.0, 29.0
    for i in recon.images:  # phone GPS: 3 m of spread, 5 m of noise
        recon.images[i].prior = PositionPrior(lat0 + 1e-5 * (i % 3), lon0, 50.0, (5.0, 5.0, 10.0), "exif")
    ok, why = positions_usable(recon, "auto")
    assert not ok and "spread" in why
    assert positions_usable(recon, "use")[0]
    for i in recon.images:  # drone GPS over 300 m
        recon.images[i].prior = PositionPrior(lat0 + 3e-4 * i, lon0, 50.0, (3.0, 3.0, 5.0), "exif")
    assert positions_usable(recon, "auto")[0]
    assert not positions_usable(recon, "ignore")[0]


def test_mask_filter(tmp_path):
    from topolux.closerange.masks import filter_points, find_mask

    recon, _, _, to_model = _ring_model()
    mask = np.zeros((240, 320), np.uint8)
    mask[80:160, 110:210] = 255  # keep only the middle of every image, where the object is
    for im in recon.images.values():
        Image.fromarray(mask).save(tmp_path / f"{im.name}.png")
    keep = filter_points(to_model([[0.5, 0.4, 0.2], [0.5, 0.4, 0.8], [2.6, 0.4, 0.2]]), recon, tmp_path)
    assert keep.tolist() == [True, False, False]
    # the JPEG copy of IMG_1.HEIC finds the mask saved under the original name
    (tmp_path / "IMG_1.HEIC.png").write_bytes(b"")
    assert find_mask(tmp_path, "IMG_1.jpg") == tmp_path / "IMG_1.HEIC.png"


def test_aruco_detection(tmp_path):
    cv2 = pytest.importorskip("cv2")
    if not hasattr(cv2, "aruco"):
        pytest.skip("OpenCV without ArUco")
    from topolux.closerange.targets import detect, marker_distances

    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    m = cv2.aruco.generateImageMarker(d, 7, 120)
    img = np.full((400, 500), 255, np.uint8)
    img[100:220, 150:270] = m
    Image.fromarray(img).convert("RGB").save(tmp_path / "t.png")
    found = detect(tmp_path / "t.png")
    assert 7 in found
    c = found[7]
    # outer corners at pixel edges 150 and 270 (pixel centres at +0.5)
    assert np.allclose(np.sort(c[:, 0])[[0, -1]], [150, 270], atol=1.0)
    assert np.allclose(np.sort(c[:, 1])[[0, -1]], [100, 220], atol=1.0)
    md = marker_distances(["T7", "T7.0", "T7.1", "T7.2", "T7.3"], 0.1)
    assert len(md) == 6 and md[4]["length"] == pytest.approx(0.1 * np.sqrt(2))


# --- full 3D mesh -------------------------------------------------------------------------------------------------


def _sphere(n=40000, seed=1):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    k = np.arange(30) + 0.5
    phi, th = np.arccos(1 - 2 * k / 30), np.pi * (1 + 5**0.5) * k
    cams = 3 * np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
    return d + rng.normal(0, 0.002, d.shape), d, cams


def test_cloud_normals_face_the_cameras():
    from topolux.mesh.engines import cloud_normals

    xyz, d, cams = _sphere()
    n = cloud_normals(xyz, cams)
    assert ((n * d).sum(1) > 0.9).mean() > 0.99
    n_in = cloud_normals(xyz, cams * 0.1)  # cameras inside: a room
    assert ((n_in * d).sum(1) < -0.9).mean() > 0.99


def test_crop_to_cloud():
    from topolux.mesh.engines import crop_to_cloud
    from topolux.mesh.mesh import Mesh

    xyz, _, _ = _sphere(5000)
    v = np.array([[0, 0, 1.0], [0.05, 0, 1.0], [0, 0.05, 1.0], [5, 5, 5], [5.1, 5, 5], [5, 5.1, 5]])
    m = crop_to_cloud(Mesh(v, np.array([[0, 1, 2], [3, 4, 5]])), xyz, 0.1)
    assert m.n_faces == 1 and m.vertices[:, 2].max() == pytest.approx(1.0)


def test_poisson_object_mesh(tmp_path):
    pytest.importorskip("pycolmap")
    from topolux.core.config import MeshSection
    from topolux.mesh.engines import ColmapPoisson, MeshInput

    xyz, _, cams = _sphere()
    m = ColmapPoisson().run(MeshInput(None, None, tmp_path, xyz, None, 2, {"centers": cams}),
                            MeshSection(backend="poisson", poisson_depth=7, poisson_trim=0.0, max_faces=20000))
    r = np.linalg.norm(m.vertices, axis=1)
    assert m.n_faces <= 20500 and np.abs(r - 1).max() < 0.05
    assert m.area() == pytest.approx(4 * np.pi, rel=0.05)


# --- end to end ---------------------------------------------------------------------------------------------------


def test_closerange_pipeline_local_scale(tmp_path):
    pytest.importorskip("pyproj")
    pytest.importorskip("pycolmap")
    import topolux
    from synthetic import FakeSfm, make_scene
    from topolux.core.registry import SFM_BACKENDS

    scene = make_scene(tmp_path)
    FakeSfm.scene = scene
    SFM_BACKENDS.register("fake")(FakeSfm)
    g = scene.gcp
    dist = lambda a, b: float(np.linalg.norm(g[a] - g[b]))  # noqa: E731
    (tmp_path / "topolux.toml").write_text(f"""
[project]
mode = "closerange"
images = "images"
workdir = "out"
[positions]
source = "none"
[sfm]
backend = "fake"
[scale]
observations = "gcp_obs.csv"
origin = "G1"
x_axis = "G2"
plane = "G3"
distances = [{{ a = "G1", b = "G2", length = {dist("G1", "G2"):.6f} }},
             {{ a = "G3", b = "G4", length = {dist("G3", "G4"):.6f} }},
             {{ a = "G1", b = "G4", length = {dist("G1", "G4"):.6f}, check = true }}]
[mesh]
poisson_depth = 7
max_faces = 20000
[compute]
threads = 2
""")
    project = topolux.Project(tmp_path)
    ctx = project.run()
    acc = json.loads(ctx.artifacts["accuracy"].read_text())
    assert acc["method"].startswith("local") and acc["target_crs"] is None
    assert acc["check_stats"]["rms"] < 0.005
    final = json.loads(ctx.artifacts["accuracy_final"].read_text())
    assert final["check_stats"]["rms"] < 0.01
    assert "dsm" not in ctx.artifacts and "ortho" not in ctx.artifacts
    assert ctx.metrics["mesh"]["faces"] > 100 and ctx.metrics["mesh"]["backend"] == "poisson"
    html = ctx.artifacts["report"].read_text()
    assert "Known distances" in html and "local, in metres" in html


def test_cli_closerange(tmp_path, capsys):
    from topolux.cli import main

    assert main(["init", str(tmp_path), "--mode", "closerange", "--video", "clip.mov", "--masks", "masks"]) == 0
    cfg = load_config(tmp_path / "topolux.toml")
    assert cfg.project.mode == "closerange" and cfg.mesh.backend == "poisson" and not cfg.dsm.enabled
    assert main(["init", str(tmp_path / "b"), "--video", "clip.mov"]) != 0  # video needs the close-range mode
    v = _pan_video(tmp_path / "pan.mp4", frames=60)
    assert main(["frames", str(v), "-o", str(tmp_path / "f"), "--max-frames", "4"]) == 0
    assert len(list((tmp_path / "f").glob("*.jpg"))) == 4 and "key frames" in capsys.readouterr().out


def test_video_frame_names_have_no_spaces(tmp_path):
    from types import SimpleNamespace

    from topolux.closerange.video import extract_keyframes, frames_folder, safe_stem
    from topolux.core.config import VideoSection

    assert safe_stem("WhatsApp Video 2026-12-14 at 17.19.17.mp4") == "WhatsApp_Video_2026-12-14_at_17.19.17"
    assert safe_stem("çay bahçesi (2).MOV") == "çay_bahçesi_2" and safe_stem(" .mp4") == "video"
    v = _pan_video(tmp_path / "WhatsApp Video 2026-12-14 at 17.19.17.mp4")
    folder = frames_folder(SimpleNamespace(image_dir=tmp_path / "images"), v)
    assert folder.name == "video_WhatsApp_Video_2026-12-14_at_17.19.17"
    r = extract_keyframes(v, folder, VideoSection(advance=0.2))
    assert r.files and all(" " not in f.name and f.name.startswith("WhatsApp_Video_") for f in r.files)


def test_auto_pairing_of_video_key_frames(tmp_path):
    """Key frames of a video: neighbours in time and look-alike frames, not every pair."""
    from topolux.core.config import SfmSection
    from topolux.sfm.colmap import choose_pairs

    rng = np.random.default_rng(1)
    (tmp_path / "video_walk").mkdir()
    ims = []
    for k in range(60):
        name = f"video_walk/walk_{k:04d}.jpg"
        Image.fromarray(rng.integers(0, 255, (40, 40, 3), np.uint8)).save(tmp_path / name)
        ims.append(ImageRecord(k + 1, name, name, 1, 40, 40))
    cfg = SfmSection(pairing="auto", sequential_overlap=10, retrieval_neighbors=5)
    pairs, used = choose_pairs(ims, tmp_path, cfg)
    assert used == "auto-video" and len(pairs) < 60 * 59 // 2 // 2
    assert {(k, k + 1) for k in range(59)} <= {tuple(p) for p in pairs}
    # a few frames only, or photos: every pair as before
    pairs, used = choose_pairs(ims[:30], tmp_path, cfg)
    assert used == "exhaustive" and len(pairs) == 30 * 29 // 2

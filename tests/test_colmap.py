"""COLMAP wrapper, without a real COLMAP: a fake runner records the calls."""

import numpy as np
import pytest
from synthetic import BROWN, FakeSfm, make_scene  # noqa: E402
from topolux.core.config import SfmSection
from topolux.core.model import Camera, ImageRecord, ImageSet, PositionPrior
from topolux.sfm.colmap import ColmapBackend, ColmapRunner
from topolux.sfm.colmap_model import read_model_txt, write_model_txt
from topolux.sfm.pairs import exhaustive_pairs, sequential_pairs, spatial_pairs

HELP = {
    "": "COLMAP 4.0.0 (Commit abc with CUDA)",
    "feature_extractor": "  --database_path arg\n  --FeatureExtraction.use_gpu arg\n  --ImageReader.camera_model arg\n"
                         "  --ImageReader.single_camera arg\n  --ImageReader.camera_params arg\n"
                         "  --FeatureExtraction.max_image_size arg\n  --SiftExtraction.max_num_features arg",
    "matches_importer": "  --database_path arg\n  --FeatureMatching.use_gpu arg",
    "global_mapper": "  --database_path arg\n  --GlobalMapper.num_threads arg",
    "model_converter": "  --input_path arg",
}


def test_model_txt_roundtrip(tmp_path):
    scene = make_scene(tmp_path / "s", 2, 2)
    FakeSfm.scene = scene
    iset = ImageSet({}, {i + 1: ImageRecord(i + 1, n, n, 1, 320, 240) for i, n in enumerate(scene.names)})
    recon = FakeSfm().run(iset, None, None, None, 1).recon
    write_model_txt(recon, tmp_path / "txt")
    back, names = read_model_txt(tmp_path / "txt")
    assert sorted(names.values()) == sorted(scene.names)
    for cid, name in names.items():
        iid = iset.by_name()[name].id
        np.testing.assert_allclose(back.poses[cid].R, recon.poses[iid].R, atol=1e-9)
    np.testing.assert_allclose(back.points, recon.points, atol=1e-6)
    assert back.track_lengths().sum() == recon.track_lengths().sum()


def test_pairs():
    assert len(exhaustive_pairs(5)) == 10
    assert sequential_pairs(5, 2).tolist() == [[0, 1], [0, 2], [1, 2], [1, 3], [2, 3], [2, 4], [3, 4]]
    xyz = np.array([[0, 0, 0], [1, 0, 0], [50, 0, 0], [51, 0, 0]], float)
    p = spatial_pairs(xyz, 1)
    assert sorted(map(tuple, p.tolist())) == [(0, 1), (2, 3)]


@pytest.mark.parametrize("gpus", [1, 0])
def test_backend_calls(tmp_path, gpus):
    scene = make_scene(tmp_path / "s", 2, 2)
    FakeSfm.scene = scene
    iset = ImageSet({1: Camera(1, "PINHOLE", 320, 240, BROWN[:4])},
                    {i + 1: ImageRecord(i + 1, n, n, 1, 320, 240,
                                        prior=PositionPrior(41.0 + 1e-4 * i, 29.0, 100.0))
                     for i, n in enumerate(scene.names)})
    truth = FakeSfm().run(iset, None, None, None, 1).recon
    calls = []

    def run(args, capture):
        if capture:
            return HELP.get(args[1] if len(args) > 2 else "", "")
        calls.append(args)
        if args[1] == "global_mapper":
            out = args[args.index("--output_path") + 1]
            write_model_txt(truth, f"{out}/0")
        if args[1] == "model_converter":
            src, dst = args[args.index("--input_path") + 1], args[args.index("--output_path") + 1]
            write_model_txt(read_model_txt(src)[0] if False else truth, dst)
        return ""

    runner = ColmapRunner("colmap", run=run, gpus=lambda: gpus)
    res = ColmapBackend(runner).run(iset, tmp_path / "s/images", tmp_path / "w", SfmSection(), threads=3)
    cmds = [c[1] for c in calls]
    assert cmds == ["feature_extractor", "matches_importer", "global_mapper", "model_converter"]
    fe = calls[0]
    assert fe[fe.index("--FeatureExtraction.use_gpu") + 1] == str(gpus)  # CUDA build, GPU only if present
    assert "--SiftExtraction.use_gpu" not in fe and "--ImageReader.camera_params" in fe
    assert res.info["pairing"] == "spatial" and res.info["mapper"] == "global_mapper"
    assert len(res.recon.poses) == 4


def _texture_crops(folder, names, size=(320, 240), step=40, seed=0):
    from PIL import Image

    rng = np.random.default_rng(seed)
    big = np.zeros((size[1], size[0] + step * len(names), 3))
    for s in (4, 8, 16, 32):  # noise at several scales gives SIFT corners at several scales
        small = rng.random((big.shape[0] // s + 1, big.shape[1] // s + 1, 3))
        big += np.kron(small, np.ones((s, s, 1)))[:big.shape[0], :big.shape[1]]
    big = (255 * (big - big.min()) / np.ptp(big)).astype(np.uint8)
    folder.mkdir(parents=True, exist_ok=True)
    for k, n in enumerate(names):
        Image.fromarray(big[:, k * step:k * step + size[0]]).save(folder / n, quality=95)


def test_names_with_spaces_are_matched(tmp_path):
    """COLMAP reads pair lists as space separated names; names with spaces get stand-ins while matching."""
    import sqlite3

    pytest.importorskip("pycolmap")
    from topolux.sfm.colmap import ColmapError
    from topolux.sfm.pycolmap_runner import PycolmapRunner

    names = [f"WhatsApp Image 2026-12-14 at 17.19.{k:02d}.jpg" for k in range(4)]
    _texture_crops(tmp_path / "img", names)

    class StopBeforeMapping(PycolmapRunner):
        def __call__(self, cmd, *a, **kw):
            if cmd in ("mapper", "global_mapper"):
                raise KeyboardInterrupt
            return super().__call__(cmd, *a, **kw)

    iset = ImageSet({1: Camera(1, "PINHOLE", 320, 240, [300, 300, 160, 120])},
                    {k + 1: ImageRecord(k + 1, n, n, 1, 320, 240) for k, n in enumerate(names)})
    with pytest.raises(KeyboardInterrupt):
        ColmapBackend(StopBeforeMapping()).run(iset, tmp_path / "img", tmp_path / "w",
                                               SfmSection(pairing="exhaustive"), threads=2)
    con = sqlite3.connect(tmp_path / "w" / "database.db")
    assert sorted(n for (n,) in con.execute("SELECT name FROM images")) == sorted(names)  # names restored
    (verified,) = con.execute("SELECT COUNT(*) FROM two_view_geometries WHERE rows > 0").fetchone()
    con.close()
    assert verified >= 3
    assert " " not in (tmp_path / "w" / "match_pairs.txt").read_text().split("\n")[0].split(" ", 1)[0]

    # images that share nothing stop with a clear message instead of an empty model
    flat = [f"blank {k}.jpg" for k in range(3)]
    from PIL import Image

    for n in flat:
        Image.new("RGB", (320, 240), (90, 90, 90)).save(tmp_path / "img" / n)
    iset2 = ImageSet({1: Camera(1, "PINHOLE", 320, 240, [300, 300, 160, 120])},
                     {k + 1: ImageRecord(k + 1, n, n, 1, 320, 240) for k, n in enumerate(flat)})
    with pytest.raises(ColmapError, match="could be matched"):
        ColmapBackend(StopBeforeMapping()).run(iset2, tmp_path / "img", tmp_path / "w2",
                                               SfmSection(pairing="exhaustive"), threads=2)


def test_model_names_keep_spaces(tmp_path):
    scene = make_scene(tmp_path / "s", 2, 1)
    FakeSfm.scene = scene
    iset = ImageSet({}, {i + 1: ImageRecord(i + 1, n, n, 1, 320, 240) for i, n in enumerate(scene.names)})
    write_model_txt(FakeSfm().run(iset, None, None, None, 1).recon, tmp_path / "txt")
    f = tmp_path / "txt" / "images.txt"
    text = f.read_text()
    for n in scene.names:
        text = text.replace(f" {n}\n", f" a  b {n}\n")
    f.write_text(text)
    _, names = read_model_txt(tmp_path / "txt")
    assert sorted(names.values()) == sorted(f"a  b {n}" for n in scene.names)


def test_photos_with_letters_outside_ascii(tmp_path, monkeypatch):
    """COLMAP sees plain names (links to the photos); the model comes back with the real names."""
    from dataclasses import replace

    from topolux.sfm.ascii import plain, plain_names

    monkeypatch.setenv("TOPOLUX_ASCII_PATHS", "1")
    assert plain("Çatı katı/İç_ğüşö.JPG") == "Cati kati/Ic_guso.JPG"
    assert len(set(plain_names(["ş.jpg", "s.jpg", "ș.jpg"]).values())) == 3
    scene = make_scene(tmp_path / "s", 2, 2)
    real = {n: f"Çatı/{n.replace('IMG', 'İç')}" for n in scene.names}
    (tmp_path / "s/images/Çatı").mkdir()
    for a, b in real.items():
        (tmp_path / "s/images" / a).rename(tmp_path / "s/images" / b)
    iset = ImageSet({1: Camera(1, "PINHOLE", 320, 240, BROWN[:4])},
                    {i + 1: ImageRecord(i + 1, real[n], real[n], 1, 320, 240,
                                        prior=PositionPrior(41.0 + 1e-4 * i, 29.0, 100.0))
                     for i, n in enumerate(scene.names)})
    FakeSfm.scene = replace(scene, names=[real[n] for n in scene.names])
    truth = FakeSfm().run(iset, None, None, None, 1).recon
    seen = []

    def run(args, capture):
        if capture:
            return HELP.get(args[1] if len(args) > 2 else "", "")
        if args[1] == "feature_extractor":
            lst = args[args.index("--image_list_path") + 1]
            seen.append((args[args.index("--image_path") + 1], open(lst).read().split()))
        if args[1] == "model_converter":  # the model as COLMAP writes it: with the names it was given
            m = truth.transform(1.0, np.eye(3), np.zeros(3), truth.frame)
            m.images = {i: replace(im, name=plain(im.name)) for i, im in truth.images.items()}
            write_model_txt(m, args[args.index("--output_path") + 1])
        if args[1] == "global_mapper":
            (tmp_path / "w/sparse/0").mkdir(parents=True, exist_ok=True)
            (tmp_path / "w/sparse/0/images.txt").write_text("")
        return ""

    res = ColmapBackend(ColmapRunner("colmap", run=run, gpus=lambda: 0)).run(
        iset, tmp_path / "s/images", tmp_path / "w", SfmSection(), threads=1)
    root, listed = seen[0]
    assert all(n.isascii() for n in listed) and root.endswith("photos")
    assert all((tmp_path / "w/photos" / n).exists() for n in listed)
    assert sorted(im.name for i, im in res.recon.images.items() if i in res.recon.poses) == sorted(real.values())


def test_features_and_matches_kept_for_a_rerun(tmp_path):
    """A second run with the same photos and settings skips the features and the matches."""
    import os

    scene = make_scene(tmp_path / "s", 2, 2)
    iset = ImageSet({1: Camera(1, "PINHOLE", 320, 240, BROWN[:4])},
                    {i + 1: ImageRecord(i + 1, n, n, 1, 320, 240, prior=PositionPrior(41.0 + 1e-4 * i, 29.0, 100.0))
                     for i, n in enumerate(scene.names)})
    FakeSfm.scene = scene
    truth = FakeSfm().run(iset, None, None, None, 1).recon
    calls = []

    def run(args, capture):
        if capture:
            return HELP.get(args[1] if len(args) > 2 else "", "")
        calls.append(args[1])
        if args[1] == "feature_extractor":
            (tmp_path / "w" / "database.db").write_bytes(b"")
        if args[1] == "model_converter":
            m = truth.transform(1.0, np.eye(3), np.zeros(3), truth.frame)
            write_model_txt(m, args[args.index("--output_path") + 1])
        if args[1] == "global_mapper":
            (tmp_path / "w/sparse/0").mkdir(parents=True, exist_ok=True)
            (tmp_path / "w/sparse/0/images.txt").write_text("")
        return ""

    def go(cfg=None):
        calls.clear()
        ColmapBackend(ColmapRunner("colmap", run=run, gpus=lambda: 0)).run(
            iset, tmp_path / "s/images", tmp_path / "w", cfg or SfmSection(), threads=1)
        return list(calls)

    assert go()[:2] == ["feature_extractor", "matches_importer"]
    assert go()[0] == "global_mapper"  # nothing to extract or match again
    seq = SfmSection(pairing="sequential", sequential_overlap=1, loop_closure=False)
    assert go(seq)[0] == "matches_importer"  # other pairs: matched again
    photo = tmp_path / "s/images" / scene.names[0]
    os.utime(photo, ns=(photo.stat().st_atime_ns, photo.stat().st_mtime_ns + 10**9))
    assert go(seq)[:2] == ["feature_extractor", "matches_importer"]
    assert go(seq.model_copy(update={"max_num_features": 4096}))[0] == "feature_extractor"


def test_mapper_steps_are_logged():
    from topolux.sfm.colmap import StepProgress

    t = StepProgress()
    for line in ["I1217 global_pipeline.cc:319] === Reconstructing component 1 / 2 with 610 images ===",
                 "I1217 global_mapper.cc:575] === Running global positioning ===",
                 "I1217 global_mapper.cc:580] Global positioning done in 1234.5 seconds",
                 "I1217 bundle_adjustment.cc:1] Global bundle adjustment iteration 2",
                 "W1217 x.cc:1] Requested to use GPU for bundle adjustment, but COLMAP was compiled without CUDA "
                 "support. Falling back to CPU-based solvers.",
                 "W1217 x.cc:1] Ceres was compiled without support for CUDA."]:
        t.feed(line)
    assert t.message == "model 1 of 2 (610 photos): bundle adjustment, round 2"
    notes = list(t.notes)
    assert notes[0] == "model 1 of 2, 610 photos"
    assert "global positioning done in 20 min 34 s" in notes
    assert sum("no GPU solvers" in n for n in notes) == 1

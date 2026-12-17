"""A block whose alignment does not fit the memory: aligned in overlapping parts and joined into one model."""

import numpy as np
import pytest
from synthetic import FakeSfm
from topolux.core import memory
from topolux.core.config import Config
from topolux.core.model import Camera, ImageRecord, ImageSet, PositionPrior

pyproj = pytest.importorskip("pyproj")


class PartsSfm(FakeSfm):
    """The fake engine, with every run in a frame of its own, as separate alignments are."""

    name = "parts_fake"
    runs = 0

    def run(self, images, image_dir, workdir, cfg, threads, **kw):
        res = super().run(images, image_dir, workdir, cfg, threads)
        PartsSfm.runs += 1
        k = PartsSfm.runs
        a = 0.5 * k
        R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        res.recon = res.recon.transform(1.0 + 0.25 * k, R, np.array([4.0 * k, -2.0, 1.0]), res.recon.frame)
        return res


def use_parts_engine(root, images_per_part: int) -> None:
    """Make the synthetic project in ``root`` align with :class:`PartsSfm`, ``images_per_part`` at once."""
    from topolux.core.registry import SFM_BACKENDS

    PartsSfm.scene = FakeSfm.scene
    PartsSfm.runs = 0
    SFM_BACKENDS.register("parts_fake")(PartsSfm)
    text = (root / "topolux.toml").read_text()
    assert 'backend = "fake"' in text
    text = text.replace('backend = "fake"', f'backend = "parts_fake"\nimages_per_part = {images_per_part}', 1)
    (root / "topolux.toml").write_text(text)


def _grid(nx: int, ny: int, step_m: float = 10.0, positions: bool = True) -> ImageSet:
    cam = Camera(1, "OPENCV", 5472, 3648, np.zeros(8))
    images = {}
    for j in range(ny):
        for i in range(nx):
            k = j * nx + i + 1
            prior = PositionPrior(41.0 + j * step_m / 111_000, 29.0 + i * step_m / 84_000, 100.0) if positions \
                else None
            images[k] = ImageRecord(k, f"IMG_{k:04d}.JPG", f"IMG_{k:04d}.JPG", 1, 5472, 3648, prior=prior)
    return ImageSet({1: cam}, images)


def test_part_size():
    from topolux.sfm import parts

    images = _grid(20, 10)
    cfg = Config()
    cfg.compute.max_memory_gb = 64.0
    assert parts.part_size(cfg, images) == 0  # 200 photos of 20 MP align at once in 64 GB
    per_photo = memory.features_per_image(5472, 3648) * memory.BYTES_PER_FEATURE
    cfg.compute.max_memory_gb = (memory.BASE_BYTES + 120.5 * per_photo) / memory.GB
    assert parts.part_size(cfg, images) == 120
    cfg.compute.split = "off"  # the whole block always at once
    assert parts.part_size(cfg, images) == 0
    cfg.sfm.images_per_part = 60  # asked for, whatever the memory
    assert parts.part_size(cfg, images) == 60
    cfg.sfm.images_per_part = 500
    assert parts.part_size(cfg, images) == 0
    with pytest.raises(ValueError):
        Config.model_validate({"sfm": {"images_per_part": 2}})


def test_parts_share_photos_with_their_neighbours():
    from topolux.sfm import parts

    images = _grid(16, 10)
    split = parts.plan_parts(images, 40, overlap=12.0)
    assert len(split) > 3 and max(len(p) for p in split) <= 40
    assert set().union(*map(set, split)) == set(images.images)
    assert parts._connected([np.array(p) for p in split])
    # without camera positions: in name order, each part sharing its last photos with the next one
    loose = _grid(16, 10, positions=False)
    split = parts.plan_parts(loose, 40, overlap=12.0)
    assert set().union(*map(set, split)) == set(loose.images)
    for a, b in zip(split, split[1:]):
        assert len(set(a) & set(b)) >= parts.MIN_OVERLAP_PHOTOS
        assert a == sorted(a)


@pytest.fixture
def scene(tmp_path):
    from synthetic import make_scene
    from test_pipeline_e2e import write_config
    from topolux.core.registry import SFM_BACKENDS

    sc = make_scene(tmp_path, nx=6, ny=5)
    FakeSfm.scene = sc
    SFM_BACKENDS.register("fake")(FakeSfm)
    write_config(tmp_path, ortho_resolution=0.5)
    text = (tmp_path / "topolux.toml").read_text().replace("[compute]\n", "[compute]\nsubmodel_overlap = 10.0\n")
    (tmp_path / "topolux.toml").write_text(text)
    return tmp_path, sc


def test_parts_are_joined_into_one_model(scene):
    """Every part in its own frame; the joined model holds every photo and every tie point once, and its
    georeferencing and adjustment are those of the block aligned at once."""
    import json

    import topolux
    from topolux.core.model import Reconstruction
    from topolux.georef.helmert import umeyama

    root, sc = scene
    whole = topolux.Project(root)
    whole.run(until="adjust")
    one = Reconstruction.load(whole.config.workdir / "sfm" / "model")
    acc_one = json.loads((whole.config.workdir / "adjust" / "accuracy.json").read_text())

    use_parts_engine(root, images_per_part=16)
    project = topolux.Project(root)
    ctx = project.run(until="adjust")
    m = ctx.metrics["sfm"]
    assert m["parts"] == PartsSfm.runs > 1 and m["parts_joined"] == m["parts"] and m["registered"] == 30
    joined = Reconstruction.load(project.config.workdir / "sfm" / "model")
    # the tie points the parts share are one point each, seen by the photos of all parts
    assert len(joined.points) == len(one.points)
    assert np.array_equal(np.sort(joined.track_lengths()), np.sort(one.track_lengths()))
    # the joined model is the block aligned at once, up to a similarity
    ids = one.registered_ids
    T = umeyama(joined.centers(ids), one.centers(ids))
    assert np.abs(T.apply(joined.centers(ids)) - one.centers(ids)).max() < 1e-6
    info = json.loads((project.config.workdir / "sfm" / "work" / "parts.json").read_text())
    assert len(info["parts"]) == m["parts"] and all(len(p["names"]) <= 16 for p in info["parts"])
    acc = json.loads((project.config.workdir / "adjust" / "accuracy.json").read_text())
    names = [r["name"] for r in acc["gcp_residuals"]], [r["name"] for r in acc["cp_residuals"]]
    assert names == ([r["name"] for r in acc_one["gcp_residuals"]], [r["name"] for r in acc_one["cp_residuals"]])
    assert names == (["G1", "G2", "G3", "G4"], ["C1", "C2"])
    assert acc["cp_stats"]["rmse_xyz"] < 1e-3
    # a second run keeps the alignment
    before = json.loads((project.config.workdir / "manifest.json").read_text())["stages"]["sfm"]
    runs = PartsSfm.runs
    project.run(until="adjust")
    assert PartsSfm.runs == runs
    assert json.loads((project.config.workdir / "manifest.json").read_text())["stages"]["sfm"] == before


def test_a_part_without_shared_photos_stays_a_further_model(scene):
    from topolux.sfm.blocks import join_parts

    _, sc = scene
    recs = {k + 1: ImageRecord(k + 1, n, n, 1) for k, n in enumerate(sc.names)}

    def part(ids):
        return PartsSfm().run(ImageSet({}, {i: recs[i] for i in ids}), None, None, None, 1).recon

    a, b, c, far = part(range(1, 16)), part(range(13, 31)), part(range(25, 31)), part(range(1, 4))
    # a part whose photos no other part holds (its own ids)
    far.poses = {i + 100: p for i, p in far.poses.items()}
    far.observations = {i + 100: o for i, o in far.observations.items()}
    joined, entries, left = join_parts([a, b, c, far])
    assert left == [3] and [e["joined"] for e in entries] == [True, True, True, False]
    assert sorted(joined.poses) == list(range(1, 31))
    assert entries[0]["shared_photos"] == 3 and entries[2]["shared_photos"] == 6

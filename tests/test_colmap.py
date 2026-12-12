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

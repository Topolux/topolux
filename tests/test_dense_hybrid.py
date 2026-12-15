"""Dense matching of blocks that mix nadir and oblique images (and flying heights)."""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("cv2")

from test_dense_speed import FakeRunner, block  # noqa: E402
from test_sgm import nadir_scene  # noqa: E402
from topolux.core.config import DenseSection  # noqa: E402
from topolux.core.model import Pose, Reconstruction  # noqa: E402
from topolux.dense import sgm  # noqa: E402
from topolux.dense.base import DenseInput, DenseResult  # noqa: E402
from topolux.dense.engines import ColmapDense, HybridDense  # noqa: E402
from topolux.georef.helmert import Similarity  # noqa: E402


def tilt(R: np.ndarray, deg: float) -> np.ndarray:
    """Camera rotation ``R`` tilted forward by ``deg`` about the camera x axis."""
    a = math.radians(deg)
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    return rx @ R


def moved(recon: Reconstruction, k: int, R=None, dz: float = 0.0) -> Reconstruction:
    out = Reconstruction(cameras=recon.cameras, images=recon.images, poses=dict(recon.poses), points=recon.points,
                         point_ids=recon.point_ids, observations=recon.observations, frame=recon.frame)
    pose = recon.poses[k]
    C = pose.center + np.array([0.0, 0.0, dz])
    R = pose.R if R is None else R
    out.poses[k] = Pose(R, -R @ C)
    return out


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    return nadir_scene(tmp_path_factory.mktemp("hyb"))


def partners_of(pairs, k):
    return {p.right if p.left == k else p.left for p in pairs if k in (p.left, p.right)}


def test_pairs_need_similar_scale_and_direction(scene):
    recon, _ = scene
    base = sgm.choose_pairs(recon, partners=8)
    assert partners_of(base, 5)
    # the same image from more than 1.5 times as high (a 400 m flight next to a 150 m one)
    high = sgm.choose_pairs(moved(recon, 5, dz=60.0), partners=8)
    assert not partners_of(high, 5)
    assert partners_of(high, 1)
    # tilted by 60 degrees: looks in another direction than its neighbours
    oblique = sgm.choose_pairs(moved(recon, 5, R=tilt(recon.poses[5].R, 60.0)), partners=8)
    assert not partners_of(oblique, 5)
    # a small tilt keeps the pairs
    assert partners_of(sgm.choose_pairs(moved(recon, 5, R=tilt(recon.poses[5].R, 10.0)), partners=8), 5)


def test_pairs_limited_to_some_images(scene):
    recon, _ = scene
    pairs = sgm.choose_pairs(recon, partners=8, images=[1, 2, 4, 5])
    assert pairs and {p.left for p in pairs} | {p.right for p in pairs} <= {1, 2, 4, 5}


def mixed_block(n_oblique=36):
    rec = block()
    for k in range(1, n_oblique + 1):
        pose = rec.poses[k]
        R = tilt(pose.R, 45.0)
        rec.poses[k] = Pose(R, -R @ pose.center)
    return rec


def test_split_views():
    rec = mixed_block()
    nadir, oblique = sgm.split_views(rec)
    assert oblique == list(range(1, 37)) and nadir == list(range(37, 73))
    assert sgm.nadir_share(rec) == pytest.approx(0.5)


class FakeSgm:
    def run(self, inp, cfg):
        self.images = list(inp.extra["sgm_images"])
        return DenseResult(np.ones((5, 3)), np.full((5, 3), 7, np.uint8), {"engine": "sgm", "pairs": 4})


def test_hybrid_runs_patchmatch_on_oblique_and_sgm_on_nadir(tmp_path):
    rec = mixed_block()
    model = tmp_path / "model"
    model.mkdir()
    seen = []
    inp = DenseInput(rec, Similarity.identity(), tmp_path, tmp_path / "work", model, 2,
                     {"progress": lambda f, msg="": seen.append(f)})
    run, fake = FakeRunner(), FakeSgm()
    res = HybridDense(ColmapDense(runner=run, gpus=[(0, 5800)]), fake).run(inp, DenseSection())
    oblique = {f"IMG_{k:04d}.JPG" for k in range(1, 37)}
    assert run.refs and set(run.refs) <= oblique
    assert fake.images == list(range(37, 73))
    assert res.xyz.shape == (8, 3) and res.rgb.shape == (8, 3)
    assert res.info["engine"] == "hybrid" and set(res.info["parts"]) == {"colmap", "sgm"}
    assert res.info["nadir_images"] == 36 and res.info["oblique_images"] == 36
    # the reference set is part of the resume stamp: other refs start the depth maps afresh
    ws = tmp_path / "work" / "colmap_dense" / "stereo"
    (ws / "old.bin").write_text("stale")
    ColmapDense(runner=FakeRunner(), gpus=[(0, 5800)]).run(inp, DenseSection())
    assert not (ws / "old.bin").exists()


def test_hybrid_without_nadir_pairs_keeps_the_patchmatch_cloud(tmp_path):
    rec = mixed_block(71)

    class NoPairs:
        def run(self, inp, cfg):
            raise RuntimeError("SGM dense matching found no image pairs with enough shared tie points")

    model = tmp_path / "model"
    model.mkdir()
    inp = DenseInput(rec, Similarity.identity(), tmp_path, tmp_path / "work", model, 2)
    res = HybridDense(ColmapDense(runner=FakeRunner(), gpus=[(0, 5800)]), NoPairs()).run(inp, DenseSection())
    assert set(res.info["parts"]) == {"colmap"} and len(res.xyz) == 3


def test_auto_picks_hybrid_for_mixed_blocks(monkeypatch):
    from topolux.stages import dense as stage

    class Gpu:
        def __init__(self, ok):
            self.ok = ok

        def gpu_usable(self):
            return self.ok

    rec = mixed_block()
    monkeypatch.setattr(stage, "colmap_runner", lambda *a, **k: Gpu(True))
    model = object()
    assert stage.pick_backend("auto", "colmap", model, rec, "balanced") == "hybrid"
    assert stage.pick_backend("auto", "colmap", model, rec, "quality") == "colmap"
    assert stage.pick_backend("auto", "colmap", model, mixed_block(72), "balanced") == "colmap"  # all oblique
    assert stage.pick_backend("auto", "colmap", model, mixed_block(4), "balanced") == "sgm"  # 94 % nadir
    monkeypatch.setattr(stage, "colmap_runner", lambda *a, **k: Gpu(False))
    assert stage.pick_backend("auto", "colmap", model, rec, "balanced") == "sgm"


def test_auto_mesh_is_3d_for_oblique_blocks():
    from topolux.stages.mesh import pick_mesh_backend

    assert pick_mesh_backend("auto", mixed_block(), True, True) == "poisson"
    assert pick_mesh_backend("auto", mixed_block(10), True, True) == "dsm"  # 14 % oblique: a nadir flight
    assert pick_mesh_backend("auto", mixed_block(0), True, True) == "dsm"
    assert pick_mesh_backend("auto", mixed_block(0), True, False) == "poisson"  # no DSM: the cloud
    assert pick_mesh_backend("auto", mixed_block(), False, True) == "dsm"  # no dense cloud
    assert pick_mesh_backend("dsm", mixed_block(), True, True) == "dsm"

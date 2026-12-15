"""The memory policy: one budget, work sized from it, the same results under a small budget."""

import numpy as np
import pytest
from topolux.core import memory
from topolux.io.cloudsource import Buckets, PointSource, load_thinned, read_region
from topolux.io.pointcloud import LasWriter, read_las, write_ply

SMALL = 64 * 2**20  # the smallest budget: far below what the test clouds need at once


@pytest.fixture(scope="module")
def cloud(tmp_path_factory):
    """Undulating ground with two flat roofs, 1.2 million points in a binary PLY."""
    rng = np.random.default_rng(7)
    n = 1_200_000
    x, y = rng.uniform(0, 300, n), rng.uniform(0, 200, n)
    z = 0.5 * np.sin(x / 25) + 0.3 * np.cos(y / 30) + rng.normal(0, 0.03, n)
    for cx, cy, h in ((80, 60, 6.0), (200, 140, 9.0)):
        roof = (np.abs(x - cx) < 15) & (np.abs(y - cy) < 10)
        z[roof] = h + rng.normal(0, 0.02, roof.sum())
    xyz = np.c_[x, y, z]
    rgb = rng.integers(60, 120, (n, 3)).astype(np.uint8)
    path = tmp_path_factory.mktemp("cloud") / "dense.ply"
    write_ply(path, xyz.astype(np.float32), rgb)
    return path


def test_budget_from_setting_and_limit():
    assert memory.budget(2.0) == 2 * memory.GB
    assert memory.total_ram() <= memory.physical_ram()
    with memory.limit(SMALL):
        assert memory.active() == SMALL
        assert memory.piece(0.25) == max(SMALL // 4, memory.MIN_PIECE)
        assert memory.count_for(1000) == memory.piece() // 1000
    assert memory.active() != SMALL


def test_array_spills_to_disk_and_cleans_up():
    with memory.limit(SMALL):
        small = memory.array((100, 100), np.float32)
        big = memory.array((4000, 4000), np.float32, fill=np.nan)
    assert isinstance(small, np.ndarray) and not isinstance(small, np.memmap)
    assert isinstance(big, np.memmap) and np.isnan(big[123, 456])
    path = big.filename
    del big
    import gc
    import os

    gc.collect()
    assert not os.path.exists(path)


def test_retry_smaller_halves_then_explains():
    seen = []

    def step():
        seen.append(memory.active())
        if len(seen) < 3:
            raise MemoryError
        return "done"

    assert memory.retry_smaller(step, "The test step", start=8 * memory.GB) == "done"
    assert seen == [8 * memory.GB, 4 * memory.GB, 2 * memory.GB]

    def never():
        raise MemoryError

    with pytest.raises(memory.OutOfMemory, match="The test step"):
        memory.retry_smaller(never, "The test step", start=memory.GB)


def test_point_source_chunks_and_buckets(cloud):
    src = PointSource.open(cloud)
    xyz, rgb = src.load()
    with memory.limit(SMALL):
        assert not src.fits()
        parts = list(src.chunks())
        assert len(parts) > 1
        assert np.array_equal(np.concatenate([p[1] for p in parts]), xyz)

        def key(p):
            return np.floor(p[:, 0] / 100).astype(np.int64)

        with Buckets(src, key, 3, with_rgb=True) as b:
            mid, mid_rgb = b.get([1])
            assert len(mid) == np.count_nonzero(key(xyz) == 1) and len(mid_rgb) == len(mid)
        thin, _ = load_thinned(src, 400, "test")
        assert 10_000 <= len(thin) < src.n
    near, _ = read_region(src, (100, 50, 120, 70))
    assert len(near) == np.count_nonzero((xyz[:, 0] >= 100) & (xyz[:, 0] <= 120) & (xyz[:, 1] >= 50)
                                         & (xyz[:, 1] <= 70))


def test_dsm_dtm_classes_same_under_small_budget(cloud, tmp_path):
    from topolux.classify.rules import classify_cloud
    from topolux.raster.dsm import build_dsm
    from topolux.raster.dtm import SmrfParams, build_dtm

    src = PointSource.open(cloud)

    def run():
        dsm = build_dsm(src, 0.25, "max", 8, bounds=(0, 0, 300, 200), workdir=tmp_path)
        dtm, res = build_dtm(src, dsm.spec, SmrfParams(), workdir=tmp_path)
        got = []
        classify_cloud(src, lambda p: np.zeros(len(p)), None, lambda a, _c, k: got.append((a, k)),
                       workdir=tmp_path)
        pts = np.concatenate([g[0] for g in got])
        cls = np.concatenate([g[1] for g in got])
        order = np.lexsort(pts.T)
        return np.array(dsm.grid), np.array(dtm), np.array(res.ground), pts[order], cls[order]

    whole = run()
    with memory.limit(SMALL):
        small = run()
    for a, b in zip(whole, small):
        assert np.array_equal(a, b, equal_nan=True)
    assert set(np.unique(whole[4])) >= {2, 6}  # ground and the two roofs


def test_las_writer_in_pieces(cloud, tmp_path):
    src = PointSource.open(cloud)
    with memory.limit(SMALL), LasWriter(tmp_path / "out.las", offset=(500000, 4000000, 100)) as w:
        for _, xyz, rgb in src.chunks():
            w.write(xyz, rgb, classification=2)
    xyz, rgb, cls = read_las(tmp_path / "out.las", with_classification=True)
    want, want_rgb = src.load()
    assert len(xyz) == src.n and (cls == 2).all()
    assert np.allclose(xyz - (500000, 4000000, 100), want, atol=6e-4)
    assert np.array_equal(rgb, want_rgb)


def test_volume_and_contours_within_budget():
    from topolux.raster.contours import block_mean
    from topolux.raster.grid import GridSpec
    from topolux.raster.volume import HeightSurface, polygon_volume
    from topolux.vector.model import Feature

    n = 2000
    yy, xx = np.mgrid[0:n, 0:n] * 0.05
    grid = np.where((xx - 50) ** 2 + (yy - 50) ** 2 < 30**2, 3.0, 0.0).astype(np.float32)
    surf = HeightSurface(grid, GridSpec(0, 100, 0.05, n, n))
    poly = Feature("Polygon", [np.array([[10, 10], [90, 10], [90, 90], [10, 90], [10, 10]], float)])
    whole = polygon_volume(surf, poly, "fixed", base_z=0.0)
    with memory.limit(SMALL):
        small = polygon_volume(surf, poly, "fixed", base_z=0.0)
        blocks = block_mean(grid, 4)
    assert small["cell_m"] > whole["cell_m"]
    assert small["cut_m3"] == pytest.approx(whole["cut_m3"], rel=1e-3)
    assert np.allclose(blocks, grid.reshape(n // 4, 4, n // 4, 4).mean(axis=(1, 3)))

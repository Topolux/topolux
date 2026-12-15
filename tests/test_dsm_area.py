"""Area and grid size of the surface model when the point cloud reaches far beyond the survey."""

from types import SimpleNamespace

import numpy as np
import pytest
from topolux.core.config import Config
from topolux.core.model import Frame
from topolux.io.cloudsource import PointSource
from topolux.raster.area import dense_bounds, photo_area, widened_outline
from topolux.raster.dsm import build_dsm, robust_bounds
from topolux.raster.grid import GridSpec
from topolux.stages.dsm import choose_area


def _block(far_share=0.01, seed=0):
    """Cameras 80 m above a 200 x 100 m field, a dense cloud on it and scattered points far away."""
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.linspace(0, 200, 11), np.linspace(0, 100, 6))
    centers = np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, 80.0)]
    n = 200_000
    ground = np.c_[rng.uniform(-20, 220, n), rng.uniform(-20, 120, n), rng.normal(0, 0.3, n)]
    k = int(n * far_share)
    ang, dist = rng.uniform(0, 2 * np.pi, k), rng.uniform(2_000, 40_000, k)
    far = np.c_[100 + dist * np.cos(ang), 50 + dist * np.sin(ang), rng.normal(0, 50, k)]
    cloud = np.vstack([ground, far])
    tie = ground[rng.choice(n, 5_000, replace=False)]
    recon = SimpleNamespace(poses={i: SimpleNamespace(center=c) for i, c in enumerate(centers)},
                            points=tie, frame=Frame())
    return recon, cloud


def _cfg(**dsm):
    return Config.model_validate({"dsm": dsm})


def test_widened_outline_is_closed_and_wider():
    ring = widened_outline(np.array([[0, 0], [10, 0], [10, 5], [0, 5.0]]), 3.0)
    assert np.allclose(ring[0], ring[-1])
    assert ring[:, 0].min() == pytest.approx(-3.0) and ring[:, 0].max() == pytest.approx(13.0)
    assert ring[:, 1].min() >= -3.0 - 1e-9 and ring[:, 1].max() <= 8.0 + 1e-9


def test_photo_area_covers_the_ground_under_the_cameras():
    recon, _ = _block()
    area, info = photo_area(recon)
    assert info["height"] == pytest.approx(80.0, abs=1.0)
    assert info["widen"] >= 1.5 * 80 - 1.5
    x0, y0, x1, y1 = area.bounds
    assert x0 < -100 and x1 > 300 and y0 < -100 and y1 > 200
    assert x1 - x0 < 600 and y1 - y0 < 500
    assert area.contains(np.array([[100.0, 50.0, 0.0], [5_000.0, 50.0, 0.0]])).tolist() == [True, False]


def test_photo_area_needs_three_cameras():
    recon = SimpleNamespace(poses={0: SimpleNamespace(center=np.zeros(3))}, points=np.zeros((0, 3)))
    assert photo_area(recon) is None


def test_photo_area_reaches_points_seen_from_the_ground():
    # ground photos along a street, the facade 60 m away: the area must still hold it
    xs = np.linspace(0, 40, 9)
    centers = np.c_[xs, np.zeros_like(xs), np.full_like(xs, 1.6)]
    rng = np.random.default_rng(1)
    facade = np.c_[rng.uniform(0, 40, 3000), np.full(3000, 60.0), rng.uniform(0, 15, 3000)]
    recon = SimpleNamespace(poses={i: SimpleNamespace(center=c) for i, c in enumerate(centers)}, points=facade)
    area, _ = photo_area(recon)
    assert area.contains(facade).all()


def test_dense_bounds_leaves_out_scattered_edge_points():
    _, cloud = _block()
    b = robust_bounds(cloud)
    assert b[2] - b[0] > 5_000  # far points are more than 0.1 % of the cloud
    d = dense_bounds(cloud, b)
    assert d[0] < 0 and d[2] > 200 and d[2] - d[0] < 1_000


def test_dsm_area_stays_near_the_cameras():
    recon, cloud = _block()
    area, keep, bounds, info = choose_area(_cfg(), recon, PointSource.from_arrays(cloud))
    assert info["area"] == "photos" and info["area_widen_m"] >= 100
    assert bounds[0] < -15 and bounds[2] > 215 and bounds[1] < -15 and bounds[3] > 115
    assert bounds[2] - bounds[0] < 600 and bounds[3] - bounds[1] < 500
    assert 0.005 < info["points_outside_fraction"] < 0.03
    dsm = build_dsm(cloud, 1.0, bounds=bounds, keep=keep)
    assert dsm.spec.res == 1.0 and dsm.asked_res is None
    assert dsm.spec.nrows * dsm.spec.ncols < 400_000


def test_points_option_covers_every_point():
    recon, cloud = _block()
    area, keep, bounds, info = choose_area(_cfg(area="points"), recon, PointSource.from_arrays(cloud))
    assert area is None and keep is None and info["area"] == "points"
    assert bounds == pytest.approx(robust_bounds(cloud))
    assert bounds[2] - bounds[0] > 5_000


def test_points_far_from_the_cameras_fall_back_to_all_points():
    recon, cloud = _block()
    cloud = cloud + [1e6, 0, 0]
    _, keep, _, info = choose_area(_cfg(), recon, PointSource.from_arrays(cloud))
    assert keep is None and info["area"] == "points"


def test_grid_too_large_is_coarsened_not_refused():
    with pytest.raises(ValueError, match="too large"):
        GridSpec.from_bounds(0, 0, 10_000, 10_000, 0.1, max_cells=1_000_000)
    spec = GridSpec.fitting(0, 0, 10_000, 10_000, 0.1, max_cells=1_000_000)
    assert spec.nrows * spec.ncols <= 1_000_000 and spec.res > 0.1
    assert GridSpec.fitting(0, 0, 10, 10, 0.1).res == 0.1


def test_build_dsm_coarsens_a_huge_extent(monkeypatch):
    from topolux.raster import grid

    monkeypatch.setattr(grid, "MAX_CELLS", 50_000)
    monkeypatch.setattr(grid.GridSpec.fitting.__func__, "__defaults__", (50_000, None))
    rng = np.random.default_rng(2)
    xyz = np.c_[rng.uniform(0, 1_000, 20_000), rng.uniform(0, 1_000, 20_000), rng.normal(0, 1, 20_000)]
    dsm = build_dsm(xyz, 1.0, fill_iterations=2)
    assert dsm.asked_res == 1.0 and dsm.spec.res in (5.0, 10.0)
    assert dsm.spec.nrows * dsm.spec.ncols <= 50_000

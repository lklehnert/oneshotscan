import numpy as np

from oneshotscan.evaluation.paired_geometry import invert_grid, affine_gauge_errors
from oneshotscan.geometry.equivariant_grid import uv_lattice
from oneshotscan.pipeline.raw_scan import sample_grid


def test_bilinear_inverse_and_affine_gauge_detect_nonlinear_error():
    uv = uv_lattice((21, 15))
    grid = uv * [700, 1000] + [30, 40]
    grid[..., 1] += 80 * np.sin(np.pi * uv[..., 0]) * (0.3 + uv[..., 1])
    queries = np.random.default_rng(34).uniform(0.03, 0.97, (120, 2))
    points = sample_grid(grid, queries)
    recovered, valid = invert_grid(grid, points)
    assert valid.all()
    assert np.allclose(recovered, queries, atol=1e-8)
    reference = queries * [800, 1100] + [7, 19]
    error, _, _ = affine_gauge_errors(recovered, valid, reference, (1200, 900))
    assert error.max() < 1e-10
    wrong = (points - [30, 40]) / [700, 1000]
    error, _, _ = affine_gauge_errors(wrong, valid, reference, (1200, 900))
    assert np.median(error) > 0.003


def test_missing_queries_remain_penalties_and_opencv_grid_inverse_is_correct():
    u, v = np.meshgrid((np.arange(17) + 0.5) / 17, (np.arange(23) + 0.5) / 23)
    grid = np.stack([u * 200 + 20, v * 300 + 30], -1)
    points = np.array([[100, 120], [105, 130], [-1000, 0]])
    uv, valid = invert_grid(grid, points, alignment="opencv")
    assert np.array_equal(valid, [True, True, False])
    assert np.allclose(uv[:2], (points[:2] - [20, 30]) / [200, 300])
    errors, _, _ = affine_gauge_errors(uv, valid, points, (400, 250))
    assert np.array_equal(errors, np.ones_like(errors))

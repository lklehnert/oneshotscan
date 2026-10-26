import numpy as np

from oneshotscan.evaluation.visuals import prediction_overlay


def test_feature_overlay_uses_predictions_without_changing_source():
    source = np.full((120, 100, 3), 0.6, dtype=np.float32)
    original = source.copy()
    row, column = np.meshgrid(
        np.linspace(20, 100, 7), np.linspace(20, 80, 7), indexing="ij"
    )
    grid = np.stack((column, row), axis=-1)
    boundary = np.array([[10, 10], [90, 10], [90, 110], [10, 110]])
    grid_before = grid.copy()
    boundary_before = boundary.copy()
    preview = prediction_overlay(source, boundary, grid)
    pixels = np.asarray(preview)

    assert preview.size == (100, 120)
    np.testing.assert_array_equal(pixels[20, 40], [230, 0, 180])
    np.testing.assert_array_equal(pixels[10, 40], [0, 220, 40])
    np.testing.assert_array_equal(pixels[0, 0], [153, 153, 153])
    np.testing.assert_array_equal(source, original)
    np.testing.assert_array_equal(grid, grid_before)
    np.testing.assert_array_equal(boundary, boundary_before)

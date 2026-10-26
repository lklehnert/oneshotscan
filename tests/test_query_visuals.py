import json

import numpy as np
from PIL import Image
import pytest

from oneshotscan.evaluation.visuals import (
    query_overlay,
    roi_overlay,
    save_query_visualizations,
)


def saved_prediction(tmp_path):
    image = np.full((48, 64, 3), 0.5, np.float32)
    boundary = np.array([[4, 4], [59, 4], [59, 43], [4, 43]], dtype=float)
    queries = np.array([[12.25, 13.5], [45.8, 28.1], [29.7, 35.2], [4, 30]])
    row, column = np.meshgrid(
        np.linspace(4, 43, 5), np.linspace(4, 59, 7), indexing="ij"
    )
    grid = np.stack((column, row), -1)
    heatmap = np.zeros((48, 64), np.float32)
    heatmap[4:44, 4:60] = np.linspace(0.01, 1, 56)[None]
    Image.fromarray(np.rint(image * 255).astype(np.uint8)).save(tmp_path / "input.png")
    np.savez_compressed(
        tmp_path / "predictions.npz",
        boundary_xy=boundary,
        image_query_xy=queries,
        predicted_paper_uv=queries / [63, 47],
        grid_xy=grid,
        roi_heatmap_photo=heatmap,
    )
    return image, boundary, queries, heatmap


def test_query_overlay_draws_saved_points_without_lattice_lines(tmp_path):
    image, boundary, queries, _ = saved_prediction(tmp_path)
    before = image.copy()
    result = np.asarray(query_overlay(image, boundary, queries, boundary_count=1))
    expected = np.rint(image * 255).astype(np.uint8)
    assert result[13, 12, 2] > result[13, 12, 0]
    assert result[30, 4, 0] > result[30, 4, 2]
    np.testing.assert_array_equal(result[22, 24], expected[22, 24])
    np.testing.assert_array_equal(image, before)


def test_roi_overlay_keeps_exact_background_and_displays_foreground(tmp_path):
    image, _, _, heatmap = saved_prediction(tmp_path)
    result = np.asarray(roi_overlay(image, heatmap))
    expected = np.rint(image * 255).astype(np.uint8)
    np.testing.assert_array_equal(result[heatmap == 0], expected[heatmap == 0])
    assert np.any(result[heatmap > 0] != expected[heatmap > 0])


def test_visualization_reads_actual_cloud_and_keeps_source_artifacts_unchanged(
    tmp_path,
):
    _, _, queries, _ = saved_prediction(tmp_path)
    original_input = (tmp_path / "input.png").read_bytes()
    original_predictions = (tmp_path / "predictions.npz").read_bytes()
    metadata = {
        "interior_queries": 3,
        "boundary_queries": 1,
        "uniform_sampling_fraction": 0.25,
        "roi_sampling_fraction": 0.75,
    }
    result = save_query_visualizations(tmp_path, sampling=metadata)
    assert result["points_drawn"] == len(queries)
    assert result["fitted_lattice_hw"] == [5, 7]
    assert result["query_population_colors_known"]
    assert result["query_coordinates"] == "predictions.npz:image_query_xy"
    assert not result["image_resizing_applied"]
    assert not result["model_inference_rerun"]
    assert (tmp_path / "input.png").read_bytes() == original_input
    assert (tmp_path / "predictions.npz").read_bytes() == original_predictions

    for name in result["output_sha256"]:
        with Image.open(tmp_path / name) as image:
            assert image.size == (64, 48)

    stored = json.loads((tmp_path / "sampling-visualization.json").read_text())
    assert stored == result

    with pytest.raises(FileExistsError):
        save_query_visualizations(tmp_path, sampling=metadata)


def test_old_cloud_without_population_labels_is_not_assigned_invented_labels(tmp_path):
    saved_prediction(tmp_path)
    result = save_query_visualizations(tmp_path)
    assert not result["query_population_colors_known"]
    assert result["colors"]["orange"] is None


@pytest.mark.parametrize("boundary_count", [-1, 9, True])
def test_query_overlay_rejects_invalid_population_counts(tmp_path, boundary_count):
    image, boundary, queries, _ = saved_prediction(tmp_path)

    with pytest.raises(ValueError, match="valid counts"):
        query_overlay(image, boundary, queries, boundary_count=boundary_count)


@pytest.mark.parametrize("interior_count", [0, 4, True])
def test_visualization_rejects_counts_inconsistent_with_saved_queries(
    tmp_path, interior_count
):
    saved_prediction(tmp_path)
    sampling = {"boundary_queries": 1, "interior_queries": interior_count}

    with pytest.raises(ValueError, match="population counts"):
        save_query_visualizations(tmp_path, sampling=sampling)

    assert not (tmp_path / "sampled-queries.png").exists()
    assert not (tmp_path / "sampling-visualization.json").exists()

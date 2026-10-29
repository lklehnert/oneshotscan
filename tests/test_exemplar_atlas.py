"""Whole-exemplar selection, source frames and oracle-only atlas controls."""

import numpy as np
import pytest
import torch

from oneshotscan.geometry.exemplar_atlas import (
    UNIT_CORNERS,
    canonical_exemplar,
    corner_homography,
    match_atlas_oracle,
    page_corners,
    project_points,
    resample_material_grid,
)


def unit_grid(shape=(17, 13)):
    vertical, horizontal = np.meshgrid(
        np.linspace(0, 1, shape[0]),
        np.linspace(0, 1, shape[1]),
        indexing="ij",
    )
    return np.stack((horizontal, vertical), axis=-1)


def curved_grid(shape=(17, 13), bend=0.08):
    grid = unit_grid(shape)
    envelope = np.sin(np.pi * grid[..., 0]) * np.sin(np.pi * grid[..., 1])
    grid[..., 0] += bend * envelope
    return grid


def native_projection(grid):
    homography = np.array([[500, 40, 60], [15, 300, 50], [0.08, 0.02, 1]])
    mapped, supported = project_points(grid, homography)
    assert supported.all()
    return mapped


def test_corner_alignment_float64_and_homography_scale():
    reference = native_projection(curved_grid())
    transform = corner_homography(UNIT_CORNERS, page_corners(reference))
    mapped, supported = project_points(curved_grid(), transform)
    rescaled, same_support = project_points(curved_grid(), transform * 1e5)
    assert supported.all()
    np.testing.assert_array_equal(supported, same_support)
    np.testing.assert_allclose(mapped, reference, atol=2e-12)
    np.testing.assert_allclose(rescaled, reference, atol=2e-12)


def test_material_resampling_preserves_all_four_endpoints():
    original = native_projection(curved_grid((11, 7)))
    resized = resample_material_grid(original, (177, 121))
    np.testing.assert_array_equal(page_corners(resized), page_corners(original))
    np.testing.assert_array_equal(resized[88, 60], original[5, 3])


def test_canonical_exemplar_removes_projectivity_without_flattening_shape():
    field = curved_grid()
    canonical = canonical_exemplar(native_projection(field), field.shape[:2])
    np.testing.assert_allclose(canonical, field, atol=2e-14)
    assert np.max(np.abs(canonical - unit_grid())) > 0.07


def test_canonical_rotation_changes_material_orientation_and_preserves_corners():
    field = native_projection(curved_grid((13, 9)))

    for turns in range(4):
        result = canonical_exemplar(field, (17, 13), quarter_turns=turns)
        np.testing.assert_allclose(page_corners(result), UNIT_CORNERS, atol=2e-14)


def test_identical_whole_exemplar_is_selected_with_native_subpixel_precision():
    bank = np.stack((unit_grid(), curved_grid()))
    reference = native_projection(bank[1])
    result = match_atlas_oracle(bank, reference, (480, 640), chunk=1)
    assert result.p95_selected_index == 1
    assert result.median_selected_index == 1
    assert result.p95_selected_errors.max() < 2e-12
    assert result.candidate_statistics[0, 1] > 15


def test_source_pixel_error_is_not_normalized_cache_error():
    bank = curved_grid()[None]
    reference = unit_grid() * [500, 300] + [60, 50]
    result = match_atlas_oracle(bank, reference, (480, 640))
    expected = np.linalg.norm((bank[0] - unit_grid()) * [500, 300], axis=-1)
    np.testing.assert_allclose(
        result.p95_selected_errors, expected.reshape(-1), atol=1e-12
    )
    np.testing.assert_allclose(
        result.candidate_statistics[0], np.quantile(expected, [0.5, 0.95]), atol=1e-12
    )


def test_selection_uses_one_whole_exemplar_instead_of_pointwise_oracle():
    reference = unit_grid() * [500, 300] + [60, 50]
    first = unit_grid()
    second = unit_grid()
    first[1:-1, 1:6, 0] += 0.05
    second[1:-1, 6:-1, 0] += 0.05
    bank = np.stack((first, second))
    result = match_atlas_oracle(bank, reference, (480, 640))
    selected = bank[result.p95_selected_index] * [500, 300] + [60, 50]
    expected = np.linalg.norm(selected - reference, axis=-1).reshape(-1)
    np.testing.assert_allclose(result.p95_selected_errors, expected, atol=1e-12)
    assert result.p95_selected_errors.max() > 20


def test_projective_poles_have_explicit_support():
    points = np.array([[0, 0], [0.5, 0.5], [1, 1]])
    homography = np.array([[1, 0, 0], [0, 1, 0], [1, 0, -0.5]])
    mapped, supported = project_points(points, homography)
    np.testing.assert_array_equal(supported, [True, False, True])
    assert np.isnan(mapped[1]).all()


def test_source_outside_points_retain_native_diagonal_penalty():
    reference = native_projection(unit_grid())
    bank = np.full((1, *reference.shape), 100.0)
    result = match_atlas_oracle(bank, reference, (480, 640))
    np.testing.assert_array_equal(result.p95_selected_errors, 800.0)


def test_float32_library_storage_does_not_introduce_pixel_scale_error():
    bank = curved_grid()[None]
    reference = native_projection(bank[0])
    result = match_atlas_oracle(bank.astype(np.float32), reference, (480, 640))
    assert result.p95_selected_errors.max() < 5e-5


@pytest.mark.parametrize("chunk", [1, 2, 8])
def test_chunk_size_preserves_selection_and_errors(chunk):
    bank = np.stack((unit_grid(), curved_grid(bend=0.02), curved_grid()))
    reference = native_projection(curved_grid(bend=0.07))
    result = match_atlas_oracle(bank, reference, (480, 640), chunk=chunk)
    baseline = match_atlas_oracle(bank, reference, (480, 640), chunk=1)
    assert result.p95_selected_index == baseline.p95_selected_index
    assert result.median_selected_index == baseline.median_selected_index
    np.testing.assert_array_equal(
        result.p95_selected_errors, baseline.p95_selected_errors
    )
    np.testing.assert_array_equal(
        result.candidate_statistics, baseline.candidate_statistics
    )


@pytest.mark.parametrize("turns", [-1, 4, 0.5, True])
def test_invalid_exemplar_rotation_is_rejected(turns):
    with pytest.raises(ValueError, match="quarter turns"):
        canonical_exemplar(unit_grid(), (9, 7), quarter_turns=turns)


def test_collinear_corners_are_rejected():
    corners = np.column_stack((np.arange(4), np.arange(4)))

    with pytest.raises(ValueError, match="stable homography|define a homography"):
        corner_homography(corners, UNIT_CORNERS)


@pytest.mark.parametrize("frame", [(0, 640), (480,), (480.0, 640)])
def test_invalid_native_source_frame_is_rejected(frame):
    with pytest.raises(ValueError, match="source frame"):
        match_atlas_oracle(unit_grid()[None], unit_grid(), frame)


def test_nan_library_entry_is_rejected():
    bank = unit_grid()[None]
    bank[0, 4, 5, 0] = np.nan

    with pytest.raises(ValueError, match="finite atlas"):
        match_atlas_oracle(bank, unit_grid(), (480, 640))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_atlas_oracle_cuda_float64_matches_cpu():
    bank = np.stack((unit_grid(), curved_grid(bend=0.02), curved_grid()))
    reference = native_projection(curved_grid(bend=0.07))
    expected = match_atlas_oracle(bank, reference, (480, 640))
    observed = match_atlas_oracle(bank, reference, (480, 640), device="cuda")
    assert observed.p95_selected_index == expected.p95_selected_index
    assert observed.median_selected_index == expected.median_selected_index
    np.testing.assert_allclose(
        observed.p95_selected_errors, expected.p95_selected_errors, atol=1e-10
    )
    np.testing.assert_allclose(
        observed.candidate_statistics, expected.candidate_statistics, atol=1e-10
    )

"""Full-support, pixel-center and matched quadrature patch sampling."""

import numpy as np
import pytest

from oneshotscan.geometry.material_patches import (
    material_patch_coordinates,
    sample_material_patch,
    sample_material_patches,
    smooth_source_displacement,
)


def affine_photo_and_chart():
    v, u = np.meshgrid(np.arange(80), np.arange(100), indexing="ij")
    gray = (u + v) / 180
    photo = np.repeat(gray[..., None], 3, axis=-1)
    vv, uu = np.meshgrid(np.linspace(0, 1, 11), np.linspace(0, 1, 13), indexing="ij")
    chart = np.stack((10 + 70 * uu, 8 + 60 * vv), -1)
    return photo, chart


def test_affine_source_pixels_and_quadrature_have_exact_pixel_centers():
    photo, chart = affine_photo_and_chart()
    patch = sample_material_patch(photo, chart, (0.4, 0.6), 0.2, 1.3, side=8)
    material = material_patch_coordinates((0.4, 0.6), 0.2, 1.3, side=8)
    expected = (18 + 70 * material[..., 0] + 60 * material[..., 1]) / 180
    expected = expected.reshape(8, 3, 8, 3).mean(axis=(1, 3))
    np.testing.assert_allclose(patch, expected, atol=3e-8)


def test_batched_sampling_matches_scalar_and_retains_per_patch_support():
    photo, chart = affine_photo_and_chart()
    centers = np.array([[0.4, 0.6], [0.7, 0.3], [0.01, 0.5]])
    patches = sample_material_patches(photo, chart, centers, 0.2, 1)

    for center, patch in zip(centers[:2], patches[:2], strict=True):
        expected = sample_material_patch(photo, chart, center, 0.2, 1)
        np.testing.assert_array_equal(patch, expected)

    assert patches[-1] is None


def test_unsupported_material_or_photo_patches_return_none():
    photo, chart = affine_photo_and_chart()
    assert sample_material_patch(photo, chart, (0.01, 0.5), 0.2, 1) is None
    assert sample_material_patch(photo, chart + 200, (0.5, 0.5), 0.2, 1) is None


def test_constant_patch_is_preserved_and_no_document_content_is_generated():
    photo, chart = affine_photo_and_chart()
    photo[:] = [0.3, 0.5, 0.7]
    patch = sample_material_patch(photo, chart, (0.5, 0.5), 0.2, 1)
    np.testing.assert_allclose(patch, 0.3 * 0.2126 + 0.5 * 0.7152 + 0.7 * 0.0722)


@pytest.mark.parametrize("mode", range(6))
def test_smooth_perturbation_is_bounded_in_source_pixels_and_vanishes_at_edges(mode):
    v, u = np.meshgrid(np.linspace(0, 1, 121), np.linspace(0, 1, 177), indexing="ij")
    displacement = smooth_source_displacement(np.stack((u, v), -1), 2.0, mode)
    assert np.linalg.norm(displacement, axis=-1).max() <= 2
    np.testing.assert_allclose(displacement[[0, -1]], 0, atol=1e-14)
    np.testing.assert_allclose(displacement[:, [0, -1]], 0, atol=1e-14)


def test_material_patch_rejects_invalid_geometry_and_dimensions():
    with pytest.raises(ValueError, match="finite center"):
        material_patch_coordinates((np.nan, 0.5), 0.2, 1)

    with pytest.raises(ValueError, match="amplitude"):
        smooth_source_displacement(np.ones((3, 2)), -1, 0)

    photo, chart = affine_photo_and_chart()
    chart[0, 0] = np.nan

    with pytest.raises(ValueError, match="finite RGB"):
        sample_material_patch(photo, chart, (0.5, 0.5), 0.2, 1)

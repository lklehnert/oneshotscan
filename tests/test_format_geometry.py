import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("torch")

from oneshotscan.aspect.training import material_dimensions
from oneshotscan.evaluation.format_geometry import (
    FORMAT_DIMENSIONS,
    observed_background,
    render_format,
    scale_material_ratio,
)


def folded_mesh():
    y, x = np.meshgrid(
        np.linspace(-0.7, 0.7, 13), np.linspace(-0.5, 0.5, 9), indexing="ij"
    )
    return np.stack((x, y + 0.03 * np.sin(4 * x), 0.08 * np.abs(x)), axis=-1)


def test_material_ratios_are_physical_and_preserve_the_source_mesh():
    mesh = folded_mesh()
    original = mesh.copy()

    for width, height in FORMAT_DIMENSIONS.values():
        for ratio in (width / height, height / width):
            scaled, factor = scale_material_ratio(mesh, ratio)
            measured_width, measured_height = material_dimensions(scaled)

            assert measured_width / measured_height == pytest.approx(ratio, rel=1e-7)
            np.testing.assert_array_equal(scaled[..., 1:], mesh[..., 1:])
            np.testing.assert_allclose(scaled[..., 0], mesh[..., 0] * factor)

    np.testing.assert_array_equal(mesh, original)

    with pytest.raises(ValueError, match="positive ratio"):
        scale_material_ratio(mesh, 0)

    with pytest.raises(ValueError, match="unreachable"):
        scale_material_ratio(mesh, 1e6)


def test_background_patch_never_contains_original_paper_or_changes_source():
    image = np.random.default_rng(37).random((90, 110, 3), dtype=np.float32)
    mask = np.zeros((90, 110), dtype=bool)
    mask[30:75, 40:85] = True
    image[mask] = [1, 0, 1]
    original = image.copy()
    patch = observed_background(image, mask)

    assert patch.ndim == 3 and min(patch.shape[:2]) >= 3
    assert not ((patch == [1, 0, 1]).all(axis=-1)).any()
    np.testing.assert_array_equal(image, original)

    with pytest.raises(ValueError, match="insufficient observed"):
        observed_background(image, np.ones(mask.shape, dtype=bool))


def test_physical_rendering_projects_known_calibration_and_both_orientations():
    texture = np.full((24, 18, 3), 0.95, dtype=np.float32)
    texture[5:8] = 0.05
    background = np.full((20, 20, 3), [0.2, 0.3, 0.4], dtype=np.float32)
    rotation = Rotation.from_euler("xyz", [12, -18, -4], degrees=True).as_matrix()

    for requested in (8.5 / 14, 14 / 8.5):
        mesh, _ = scale_material_ratio(folded_mesh(), requested)
        image, intrinsics, xy, mask = render_format(mesh, texture, background, rotation)

        assert image.shape == (320, 320, 3)
        assert xy.shape == (*mesh.shape[:2], 2)
        assert not mask[0].any() and not mask[-1].any()
        assert intrinsics[0, 0] != intrinsics[1, 1]
        assert np.isfinite(image).all() and 0 <= image.min() <= image.max() <= 1
        expected_background = np.broadcast_to([0.2, 0.3, 0.4], image[~mask].shape)
        np.testing.assert_allclose(image[~mask], expected_background, atol=1e-7)
        # The renderer mixes 25% white into the texture before shading;
        # dark printed pixels therefore remain below .3, rather than .2.
        assert ((image[mask] < 0.3).all(axis=-1)).any()

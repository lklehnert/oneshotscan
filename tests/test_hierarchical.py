import numpy as np
import pytest

from oneshotscan.geometry.resample import bilinear_samples
from oneshotscan.markers.virtual_uv import (
    ANCHOR_DIAMETER_RATIO,
    HIERARCHICAL_PROFILE,
    TILE_SIZE,
    _material_texture,
    render_virtual_uv,
)


def appearance():
    axis = np.arange(TILE_SIZE) - TILE_SIZE // 2
    row, column = np.meshgrid(axis, axis, indexing="ij")
    dot = np.exp(-(row**2 + column**2) / 8.0)
    tile = np.empty((TILE_SIZE, TILE_SIZE, 3), dtype=np.float32)
    tile[:] = [0.02, 0.18, 0.8]
    tile += dot[..., None] * np.array([0.04, 0.5, 0.1])
    row, column = np.meshgrid(np.arange(89), np.arange(61), indexing="ij")
    grid = np.stack((20 + 5 * column, 20 + 5 * row), axis=-1).astype(float)
    return tile, np.array([0.01, 0.02, 0.1]), grid


def test_hierarchical_texture_enlarges_only_existing_anchor_tiles():
    tile, _, _ = appearance()
    original = tile.copy()
    plain = _material_texture(tile)
    explicit_default = _material_texture(tile, hierarchical_anchors=False)
    hierarchical = _material_texture(tile, hierarchical_anchors=True)
    selected = np.zeros(plain.shape[:2], dtype=bool)

    for row in range(4, 85, 10):
        for column in range(3, 58, 9):
            center_y = row * TILE_SIZE
            center_x = column * TILE_SIZE
            selected[
                center_y - 16 : center_y + 16,
                center_x - 16 : center_x + 16,
            ] = True
            np.testing.assert_array_equal(
                hierarchical[center_y, center_x], plain[center_y, center_x]
            )
            assert (
                hierarchical[center_y, center_x + 4, 1]
                > plain[center_y, center_x + 4, 1] + 0.2
            )

    np.testing.assert_array_equal(plain, explicit_default)
    np.testing.assert_array_equal(hierarchical[~selected], plain[~selected])
    np.testing.assert_array_equal(tile, original)
    assert selected.sum() == 63 * TILE_SIZE**2


def test_hierarchical_render_retains_centers_dense_dots_and_visibility():
    tile, background, grid = appearance()
    mask = np.ones((490, 350), dtype=bool)
    mask[:30] = False
    image, valid, receipt = render_virtual_uv(
        grid,
        mask.shape,
        tile,
        background,
        visibility_mask=mask,
        hierarchical_anchors=True,
    )
    plain, _, _ = render_virtual_uv(grid, mask.shape, tile, background)
    center = grid[4, 3]
    offset = (center + [1.0, 0.0])[None]
    enlarged, _ = bilinear_samples(image, offset)
    ordinary, _ = bilinear_samples(plain, offset)
    regular = grid[5, 3].astype(int)

    assert enlarged[0, 1] > ordinary[0, 1] + 0.1
    np.testing.assert_array_equal(
        image[regular[1], regular[0]], plain[regular[1], regular[0]]
    )
    assert receipt["profile"] == HIERARCHICAL_PROFILE
    assert receipt["anchor_diameter_ratio"] == ANCHOR_DIAMETER_RATIO
    assert len(receipt["anchor_lattice_rows"]) == 9
    assert len(receipt["anchor_lattice_columns"]) == 7
    assert not valid[~mask].any()
    assert np.isfinite(image).all()
    assert image.min() >= 0 and image.max() <= 1


def test_hierarchical_profile_flag_is_explicit():
    tile, background, grid = appearance()

    with pytest.raises(ValueError, match="boolean hierarchical"):
        render_virtual_uv(
            grid, (490, 350), tile, background, hierarchical_anchors="false"
        )

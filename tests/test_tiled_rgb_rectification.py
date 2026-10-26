"""Global-coordinate tiling preserves full-page maps and observed source pixels."""

import numpy as np
import pytest

from oneshotscan.geometry.interpolation import (
    BackwardMap,
    BilinearGridMap,
    dense_backward_map,
)
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.geometry.resample import resample, resample_bilinear_tiled
from oneshotscan.geometry.rgb_rectification import (
    automatic_output_shape,
    rectify_rgb,
    rgb_backward_map,
)


def curved_page():
    mask = np.zeros((181, 149), dtype=bool)
    mask[15:166, 18:131] = True
    v, u = np.meshgrid(np.linspace(0, 1, 13), np.linspace(0, 1, 11), indexing="ij")
    x = 18 + 112 * u + 2 * np.sin(np.pi * v) * np.sin(np.pi * u)
    y = 15 + 150 * v + 2 * np.sin(2 * np.pi * u) * np.sin(np.pi * v)
    return {"mask": mask}, np.stack((x, y), axis=-1)


@pytest.mark.parametrize("reflected", [False, True])
def test_prepared_grid_matches_dense_interpolation_and_topology(reflected):
    _, grid = curved_page()

    if reflected:
        grid = grid[:, ::-1]

    spec = GridSpec(*grid.shape[:2])
    interpolator = BilinearGridMap.prepare(spec, grid.reshape(-1, 2))
    v, u = np.meshgrid(np.linspace(0, 1, 193), np.linspace(0, 1, 137), indexing="ij")
    actual = interpolator.sample(v, u)
    expected = dense_backward_map(spec, grid.reshape(-1, 2), v.shape)

    np.testing.assert_allclose(actual.xy, expected.xy, atol=2e-5, rtol=0)
    np.testing.assert_array_equal(actual.valid, expected.valid)
    np.testing.assert_array_equal(actual.support, expected.support)
    assert actual.diagnostics == expected.diagnostics


def test_prepared_grid_keeps_crossed_cells_invalid():
    spec = GridSpec(4, 4)
    grid = spec.uv().reshape(4, 4, 2).copy()
    grid[1, 1] = grid[2, 2]
    interpolator = BilinearGridMap.prepare(spec, grid.reshape(-1, 2))
    v, u = np.meshgrid(np.linspace(0, 1, 29), np.linspace(0, 1, 23), indexing="ij")
    actual = interpolator.sample(v, u)
    expected = dense_backward_map(spec, grid.reshape(-1, 2), v.shape)

    assert not actual.valid.all()
    np.testing.assert_array_equal(actual.valid, expected.valid)
    assert actual.diagnostics == expected.diagnostics


@pytest.mark.parametrize("tile_rows", [1, 2, 7, 32, 1000])
@pytest.mark.parametrize("rotated", [False, True])
def test_boundary_correction_uses_global_coordinates_and_derivative_halos(
    tile_rows, rotated
):
    boundary, grid = curved_page()

    if rotated:
        boundary = {"mask": np.rot90(boundary["mask"])}
        grid = np.stack((grid[..., 1], 148 - grid[..., 0]), axis=-1)

    expected = rgb_backward_map(boundary, grid, (237, 163), tile_rows=1000)
    actual = rgb_backward_map(boundary, grid, (237, 163), tile_rows=tile_rows)

    np.testing.assert_array_equal(actual.xy, expected.xy)
    np.testing.assert_array_equal(actual.valid, expected.valid)
    assert actual.diagnostics["predicted_mask_footprint_coverage"] == 1
    assert actual.diagnostics["maximum_map_tile_pixels"] <= (tile_rows + 2) * 163


@pytest.mark.parametrize("channels", [None, 3])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("tile_rows", [1, 9, 256])
def test_tiled_bilinear_sampling_matches_reference(channels, masked, tile_rows):
    rng = np.random.default_rng(49)
    shape = (83, 97) if channels is None else (83, 97, channels)
    source = rng.random(shape, dtype=np.float32)
    mask = np.zeros(shape[:2], dtype=bool)
    mask[8:76, 11:87] = True
    mask[30:39, 43:52] = False
    x, y = np.meshgrid(np.linspace(9.9, 87.1, 79), np.linspace(6.9, 76.1, 91))
    x += 0.25 * np.sin(y / 10)
    xy = np.stack((x, y), axis=-1).astype(np.float32)
    valid = np.ones(x.shape, dtype=bool)
    valid[20:22, 30:37] = False
    xy[20:22, 30:37] = np.nan
    backward = BackwardMap(
        xy, valid, valid.astype(np.float32), {}, mask if masked else None
    )
    expected = resample(source, backward)
    actual = resample_bilinear_tiled(source, backward, tile_rows=tile_rows)

    np.testing.assert_array_equal(actual.valid, expected.valid)
    np.testing.assert_allclose(actual.image, expected.image, rtol=0, atol=1e-7)
    assert actual.diagnostics["maximum_tile_pixels"] <= tile_rows * xy.shape[1]


def test_tiled_sampler_keeps_out_of_photo_queries_invalid():
    source = np.full((20, 30, 3), 0.4, dtype=np.float32)
    xy = np.array(
        [[[-3, 2], [4.5, 5.1], [40, 8]], [[31, 40], [32, 42], [33, 43]]],
        dtype=np.float32,
    )
    backward = BackwardMap(xy, np.ones((2, 3), bool), np.ones((2, 3)), {})
    expected = resample(source, backward)
    actual = resample_bilinear_tiled(source, backward, tile_rows=1)

    np.testing.assert_array_equal(actual.valid, expected.valid)
    np.testing.assert_array_equal(actual.image, expected.image)


def test_source_native_resolution_has_no_1200_pixel_cap_and_filters_background():
    height, width = 1501, 1101
    photo = np.full((height, width, 3), [1, 0, 1], dtype=np.float32)
    mask = np.zeros((height, width), dtype=bool)
    mask[40:1461, 40:1061] = True
    photo[mask] = [0.2, 0.6, 0.9]
    row, column = np.meshgrid(
        np.linspace(40, 1460, 13), np.linspace(40, 1060, 11), indexing="ij"
    )
    grid = np.stack((column, row), axis=-1)
    restored = rectify_rgb(photo, {"mask": mask}, {"xy": grid}, 1020 / 1420)

    assert max(restored.result.image.shape[:2]) > 1200
    assert max(restored.result.image.shape[:2]) <= 1420
    assert restored.result.valid.all()
    np.testing.assert_allclose(
        restored.result.image,
        np.broadcast_to([0.2, 0.6, 0.9], restored.result.image.shape),
        atol=1e-7,
    )
    assert restored.backward.diagnostics["predicted_mask_footprint_coverage"] == 1
    assert not restored.diagnostics["content_generation"]
    assert restored.result.diagnostics["maximum_source_roi_pixels"] < mask.size / 4
    assert (
        restored.result.diagnostics["maximum_tile_pixels"]
        <= 128 * restored.result.image.shape[1]
    )


def test_output_sizing_can_support_500_dpi_pixel_dimensions_without_physical_size_claim():
    _, grid = curved_page()
    scaled = grid * (5846 / 150)
    portrait = automatic_output_shape(210 / 297, scaled)
    landscape = automatic_output_shape(297 / 210, scaled)

    assert max(portrait) >= 5845
    assert max(landscape) >= 5845
    assert abs((portrait[1] - 1) / (portrait[0] - 1) - 210 / 297) < 0.001
    assert abs((landscape[1] - 1) / (landscape[0] - 1) - 297 / 210) < 0.001
    assert max(automatic_output_shape(210 / 297, scaled, maximum_edge=1200)) == 1200


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_tile_sizes_are_rejected(value):
    boundary, grid = curved_page()

    with pytest.raises(ValueError, match="integers"):
        rgb_backward_map(boundary, grid, (23, 19), tile_rows=value)

    xy = np.zeros((3, 3, 2), dtype=np.float32)
    backward = BackwardMap(xy, np.ones((3, 3), bool), np.ones((3, 3)), {})

    with pytest.raises(ValueError, match="positive integer"):
        resample_bilinear_tiled(np.zeros((3, 3)), backward, tile_rows=value)


@pytest.mark.parametrize("value", [63, True, 1200.5, float("nan")])
def test_invalid_optional_output_limits_are_rejected(value):
    _, grid = curved_page()

    with pytest.raises(ValueError, match="Maximum edge"):
        automatic_output_shape(0.7, grid, maximum_edge=value)


def test_read_only_float_source_is_reused_without_mutation():
    from oneshotscan.geometry.resample import as_float_image

    source = np.random.default_rng(87).random((23, 31, 3), dtype=np.float32)
    original = source.copy()
    source.setflags(write=False)
    copied = as_float_image(source)
    shared = as_float_image(source, copy=False)

    assert not np.shares_memory(source, copied)
    assert np.shares_memory(source, shared)

    x, y = np.meshgrid(np.arange(31), np.arange(23))
    xy = np.stack((x, y), axis=-1).astype(np.float32)
    backward = BackwardMap(xy, np.ones((23, 31), bool), np.ones((23, 31)), {})
    actual = resample_bilinear_tiled(source, backward, tile_rows=5)

    np.testing.assert_array_equal(source, original)
    np.testing.assert_array_equal(actual.image, original)

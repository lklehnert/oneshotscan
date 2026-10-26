from pathlib import Path

import numpy as np
import pytest

from oneshotscan.data.io import write_json
from oneshotscan.geometry.resample import bilinear_samples
from oneshotscan.markers.virtual_uv import (
    TILE_SIZE,
    fit_uvdoc_appearance,
    load_appearance,
    prepare_virtual_development,
    render_virtual_uv,
)


def appearance_fixture():
    row, column = np.meshgrid(
        np.arange(TILE_SIZE) - TILE_SIZE // 2,
        np.arange(TILE_SIZE) - TILE_SIZE // 2,
        indexing="ij",
    )
    dot = np.exp(-(row**2 + column**2) / 8.0)
    tile = np.zeros((TILE_SIZE, TILE_SIZE, 3), dtype=np.float32)
    tile[:] = [0.02, 0.18, 0.8]
    tile += dot[..., None].astype(np.float32) * [0.04, 0.5, 0.1]
    grid_row, grid_column = np.meshgrid(np.arange(89), np.arange(61), indexing="ij")
    grid = np.stack((20 + 5 * grid_column, 20 + 5 * grid_row), axis=-1).astype(float)
    return tile, np.array([0.01, 0.02, 0.1]), grid


def test_virtual_uv_keeps_material_dot_centers_and_does_not_modify_inputs():
    tile, background, grid = appearance_fixture()
    original_tile = tile.copy()
    original_grid = grid.copy()
    image, valid, receipt = render_virtual_uv(grid, (490, 350), tile, background)
    center = grid[10, 10].astype(int)
    dot = image[center[1], center[0], 1]
    between, inside = bilinear_samples(image, (grid[10, 10] + [2.5, 2.5])[None])

    assert inside.all()
    assert dot > between[0, 1] + 0.25
    assert receipt["rendered_triangles"] == 88 * 60 * 2
    assert np.isfinite(image).all()
    assert image.min() >= 0 and image.max() <= 1
    np.testing.assert_array_equal(
        image[~valid],
        np.broadcast_to(background, image.shape)[~valid].astype(np.float32),
    )
    np.testing.assert_array_equal(tile, original_tile)
    np.testing.assert_array_equal(grid, original_grid)


def test_virtual_uv_respects_visibility_and_preserves_dot_phase_under_affine_warp():
    tile, background, grid = appearance_fixture()
    grid[..., 0] += 0.1 * (grid[..., 1] - 20)
    mask = np.zeros((490, 400), dtype=bool)
    mask[50:430, 50:300] = True
    image, valid, receipt = render_virtual_uv(
        grid, mask.shape, tile, background, visibility_mask=mask
    )
    point = grid[20, 20]
    values, inside = bilinear_samples(image, point[None])
    between, _ = bilinear_samples(image, (point + [2.75, 2.5])[None])

    assert inside.all()
    assert values[0, 1] > between[0, 1] + 0.2
    assert not valid[~mask].any()
    assert receipt["visible_pixels"] == int(valid.sum())


def test_virtual_uv_rejects_invalid_geometry_and_appearance():
    tile, background, grid = appearance_fixture()

    with pytest.raises(ValueError, match="nondegenerate"):
        render_virtual_uv(np.zeros_like(grid), (490, 350), tile, background)

    with pytest.raises(ValueError, match="32x32"):
        render_virtual_uv(grid, (490, 350), tile[:16], background)

    with pytest.raises(ValueError, match="visibility"):
        render_virtual_uv(
            grid, (490, 350), tile, background, visibility_mask=np.zeros((2, 2))
        )

    with pytest.raises(ValueError, match="Illumination"):
        render_virtual_uv(
            grid, (490, 350), tile, background, illumination_rgb=np.zeros((2, 2, 3))
        )


def test_appearance_fitting_rejects_non_uvdoc_training_before_io(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    (source / "sample.npz").touch()
    manifest = source / "manifest.json"
    write_json(
        manifest,
        {
            "schema_version": 1,
            "samples": [
                {
                    "id": "00_00000_1",
                    "path": "sample.npz",
                    "geometry_id": "fixture-only",
                    "source_dataset": "synthetic-strip",
                    "split": "train",
                }
            ],
        },
    )
    output = tmp_path / "appearance.npz"

    with pytest.raises(ValueError, match="UVDoc raw training"):
        fit_uvdoc_appearance(manifest, tmp_path / "absent", output)

    assert not output.exists()


def test_development_synthesis_rejects_test_split_before_io(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    manifest = source / "manifest.json"
    write_json(manifest, {"schema_version": 1, "samples": []})
    output = tmp_path / "forbidden"

    with pytest.raises(ValueError, match="train/validation"):
        prepare_virtual_development(manifest, source, source, output, split="test")

    assert not output.exists()


def test_uv_appearance_fit_uses_only_actual_training_captures(tmp_path):
    project = Path(__file__).resolve().parents[1]
    manifest = project / "data/uvdoc-interior-512/manifest.json"
    raw = project / "data/uvdoc-raw-development"

    if not manifest.is_file() or not (raw / "samples/uv/00_00000_1.png").is_file():
        pytest.skip("Real UVDoc training captures are not installed")

    output = tmp_path / "appearance.npz"
    receipt = fit_uvdoc_appearance(
        manifest, raw, output, capture_count=1, patches_per_capture=4
    )
    tile, background, recovered = load_appearance(output)

    assert tile.shape == (32, 32, 3)
    assert background.shape == (3,)
    assert recovered == receipt
    assert receipt["fit_split"] == "train"
    assert receipt["training_captures"][0]["id"] == "00_00000_1"
    assert receipt["patches"] == 4
    assert tile[16, 16, 1] > tile[0, 0, 1]
    assert output.with_suffix(".json").is_file()

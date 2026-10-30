import numpy as np
import pytest
import torch

from oneshotscan.geometry.deformation_tokens import RGBDeformationTokens, TokenConfig
from oneshotscan.geometry.resample import resample
from oneshotscan.pipeline.deformation_token_scanner import DeformationTokenScanner


def save_tiny_checkpoint(path):
    config = TokenConfig(
        grid_hw=(17, 13), stages=2, vocabulary=8, width=32, layers=1, image_edge=128
    )
    books = torch.zeros(2, 8, 162)
    model = RGBDeformationTokens(config, books)
    payload = {
        "identity": {
            "schema": "oneshotscan-deformation-tokens-v1",
            "config": config.payload(),
        },
        "step": 1,
        "model": model.state_dict(),
    }
    torch.save(payload, path)
    return payload


def test_rgb_only_scanner_preserves_exact_source_samples_and_all_sides(tmp_path):
    path = tmp_path / "checkpoint.pt"
    save_tiny_checkpoint(path)
    scanner = DeformationTokenScanner(path, maximum_output_edge=256)
    rng = np.random.default_rng(5)
    photo = rng.uniform(0.15, 0.9, (180, 240, 3)).astype(np.float32)
    result = scanner.scan(photo)
    backward = result["restoration"].backward
    replay = resample(photo, backward)
    assert np.array_equal(replay.image, result["restoration"].result.image)
    assert backward.valid.all()
    assert result["grid"]["xy"].shape == (17, 13, 2)
    expected = np.array(
        [[[35.5, 26.5], [203.5, 26.5]], [[35.5, 152.5], [203.5, 152.5]]]
    )
    np.testing.assert_allclose(
        result["grid"]["xy"][[0, -1]][:, [0, -1]], expected, atol=2e-5
    )
    assert result["diagnostics"]["supplied_geometry_at_inference"] is False
    assert result["restoration"].illumination.shape[:2] == backward.valid.shape
    assert result["geometry_parameters"]["shape_code_indices"].shape == (6, 2)
    assert scanner.receipt["prior_coarse_model"] is None


def test_scanner_rejects_non_rgb_and_wrong_checkpoint_family(tmp_path):
    path = tmp_path / "checkpoint.pt"
    payload = save_tiny_checkpoint(path)
    scanner = DeformationTokenScanner(path)

    with pytest.raises(ValueError, match="RGB"):
        scanner.scan(np.ones((32, 32), dtype=np.float32))

    payload["identity"]["schema"] = "unrelated-model"
    torch.save(payload, path)

    with pytest.raises(ValueError, match="deformation-token"):
        DeformationTokenScanner(path)


def test_unsupported_predicted_geometry_is_not_replaced_by_a_crop(tmp_path):
    path = tmp_path / "checkpoint.pt"
    payload = save_tiny_checkpoint(path)
    payload["model"]["pose.2.bias"][2] = 3
    torch.save(payload, path)
    scanner = DeformationTokenScanner(path, maximum_output_edge=128)
    photo = np.full((120, 160, 3), 0.8, dtype=np.float32)

    with pytest.raises(ValueError):
        scanner.scan(photo)


def test_material_origin_uses_native_photo_axes_after_square_analysis(tmp_path):
    path = tmp_path / "checkpoint.pt"
    payload = save_tiny_checkpoint(path)
    payload["model"]["pose.2.bias"] = torch.tensor(
        [0.6, -0.2, 0.0, 0.1, 0.7, 0.0, np.log(2)], dtype=torch.float32
    )
    torch.save(payload, path)
    scanner = DeformationTokenScanner(path, maximum_output_edge=256)
    photo = np.full((180, 1000, 3), 0.8, dtype=np.float32)
    result = scanner.scan(photo)
    grid = result["grid"]["xy"]
    corners = grid[[0, 0, -1, -1], [0, -1, -1, 0]]
    assert grid.shape == (13, 17, 2)
    assert corners.sum(-1).argmin() == 0
    assert result["diagnostics"]["native_material_quarter_turns_ccw"] == 3
    np.testing.assert_allclose(result["aspect"]["width_over_height"], 0.5, rtol=1e-6)
    np.testing.assert_allclose(grid[0, 0], [99.5, 143.5], atol=3e-5)
    replay = resample(photo, result["restoration"].backward)
    np.testing.assert_array_equal(replay.image, result["restoration"].result.image)

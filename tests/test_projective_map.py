"""Contracts for the independently trained projective-normalized geometry model."""

import cv2
import numpy as np
import pytest
import torch

from oneshotscan.geometry.dense_map import load_dense_checkpoint
from oneshotscan.geometry.map_training import (
    create_geometry_model,
    save_geometry_checkpoint,
)
from oneshotscan.geometry.projective_map import (
    ProjectiveBackwardMap,
    ProjectiveMapConfig,
    mask_homographies,
    pole_free,
    transform_normalized,
)


def quadrilateral_mask(points=None):
    if points is None:
        points = [[18, 12], [111, 24], [103, 116], [27, 106]]

    mask = np.zeros((128, 128), np.uint8)
    cv2.fillConvexPoly(mask, np.asarray(points, np.int32), 1)
    return torch.from_numpy(mask[None, None].astype(np.float32))


def small_model():
    return ProjectiveBackwardMap(
        ProjectiveMapConfig(
            input_size=128,
            grid_rows=17,
            grid_cols=13,
            base_channels=16,
            coordinate_channels=True,
        )
    )


def test_scanner_accepts_projective_backend_before_loading_assets(monkeypatch):
    from oneshotscan.pipeline import scanner

    class AssetsReached(Exception):
        pass

    def require_assets(assets):
        raise AssetsReached

    monkeypatch.setattr(scanner, "require_assets", require_assets)
    assert scanner.grid_backend_name("projective-unet") == (
        "projective-normalized spatial PAPER uv to IMAGE xy map"
    )

    with pytest.raises(AssetsReached):
        scanner.GeometryScanner(grid_backend="projective-unet")

    with pytest.raises(ValueError, match="Unknown grid backend"):
        scanner.GeometryScanner(grid_backend="unsupported-projective-backend")


def test_projective_default_configuration_and_validation():
    config = ProjectiveMapConfig()
    assert config.grid_hw == (177, 121)
    assert config.canonical_padding == 0.025

    for padding in (float("nan"), -0.01, 0.251, True):
        with pytest.raises(ValueError, match="padding"):
            ProjectiveMapConfig(canonical_padding=padding)


def test_mask_normalization_retains_all_foreground_components():
    mask = quadrilateral_mask()
    mask[:, :, 58:64, 60:67] = 0
    mask[:, :, 5:10, 4:9] = 1
    transforms, accepted = mask_homographies(
        mask, padding=0.025, prediction_extent=2.05
    )
    assert accepted == (True,)
    rows, columns = np.nonzero(mask[0, 0].numpy())
    source = np.column_stack(
        (2 * columns / 127 - 1, 2 * rows / 127 - 1, np.ones(len(rows)))
    )
    canonical = source @ np.linalg.inv(transforms[0].numpy()).T
    canonical = canonical[:, :2] / canonical[:, 2:]
    assert np.max(np.abs(canonical)) < 1
    assert pole_free(transforms[0].numpy(), 2.05)


def test_boolean_foreground_masks_preserve_float_homographies():
    model = small_model().eval()
    mask = quadrilateral_mask()
    transforms, accepted = mask_homographies(
        mask.bool(), padding=0.025, prediction_extent=2.05
    )
    assert transforms.dtype == torch.float32
    assert accepted == (True,)

    rgb = torch.rand(1, 3, 128, 128)

    with torch.no_grad():
        boolean_result = model(rgb, mask.bool())
        float_result = model(rgb, mask)

    for first, second in zip(boolean_result, float_result, strict=True):
        torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_projective_composition_roundtrip_is_subpixel():
    transform = torch.tensor(
        [[[0.7, 0.05, 0.1], [0.03, 0.75, -0.1], [0.05, -0.04, 1.0]]]
    )
    torch.manual_seed(22)
    points = torch.rand(1, 19, 17, 2) * 2 - 1
    warped = transform_normalized(points, transform)
    restored = transform_normalized(warped, torch.linalg.inv(transform))
    torch.testing.assert_close(restored, points, atol=5e-7, rtol=1e-6)


def test_zero_residual_matches_analytic_projective_mapping():
    model = small_model().eval()
    mask = quadrilateral_mask()
    rgb = torch.rand(1, 3, 128, 128)
    canonical_rgb, canonical_mask, homographies = model.canonicalize(rgb, mask)
    assert canonical_rgb.shape == rgb.shape
    assert canonical_mask.shape == mask.shape
    assert not canonical_rgb.requires_grad
    assert set(canonical_mask.unique().tolist()) <= {0, 1}
    assert model.last_projective_acceptance == (True,)
    canonical_points = 2 * model.material.permute(0, 2, 3, 1) - 1
    expected = (transform_normalized(canonical_points, homographies) + 1) / 2

    with torch.no_grad():
        xy, shape = model(rgb, mask)

    torch.testing.assert_close(xy.permute(0, 2, 3, 1), expected)
    assert torch.count_nonzero(shape) == 0
    assert (xy - model.material).abs().max() > 0.05
    details = model.describe_mapping()
    assert details["canonical_pose_source"] == "predicted foreground mask only"
    assert details["initialization"].startswith("independent weights")


def test_image_orientation_and_batch_transforms_are_independent():
    model = small_model().eval()
    portrait = quadrilateral_mask([[35, 12], [89, 18], [95, 115], [28, 109]])
    landscape = portrait.transpose(-1, -2)
    mask = torch.cat((portrait, landscape))
    rgb = torch.rand(2, 3, 128, 128)

    with torch.no_grad():
        xy, shape = model(rgb, mask)

    assert xy.shape == (2, 2, 17, 13)
    assert shape.shape == (2, 3, 17, 13)
    assert torch.isfinite(xy).all()
    assert not torch.allclose(xy[0], xy[1])


def test_projective_pole_guard_covers_prediction_extremes():
    perspective = np.array([[1.0, 0, 0], [0, 1, 0], [0.8, 0, 1]])
    assert pole_free(perspective, 1)
    assert not pole_free(perspective, 2.05)
    assert not pole_free(np.zeros((3, 3)), 2.05)
    assert pole_free(np.eye(3), 2.05)


def test_degenerate_contour_uses_safe_original_frame():
    mask = torch.zeros(1, 1, 128, 128)
    mask[:, :, 64, 10:110] = 1
    transforms, accepted = mask_homographies(
        mask, padding=0.025, prediction_extent=2.05
    )
    assert accepted == (False,)
    torch.testing.assert_close(transforms, torch.eye(3)[None])


@pytest.mark.parametrize("kind", ["empty", "nonfinite", "shape"])
def test_invalid_foreground_fails_explicitly(kind):
    mask = quadrilateral_mask()

    if kind == "empty":
        mask.zero_()
    elif kind == "nonfinite":
        mask[0, 0, 0, 0] = float("nan")
    else:
        mask = mask[:, 0]

    with pytest.raises(ValueError):
        mask_homographies(mask, padding=0.025, prediction_extent=2.05)


def test_factory_and_strict_checkpoint_roundtrip(tmp_path):
    model = create_geometry_model(
        "projective-unet",
        input_size=128,
        dense_channels=16,
        coordinate_channels=True,
    )
    assert type(model) is ProjectiveBackwardMap
    checkpoint = tmp_path / "projective.pt"
    save_geometry_checkpoint(checkpoint, model, {"experiment": "roundtrip"})
    loaded, metadata = load_dense_checkpoint(checkpoint)
    assert loaded.config == model.config
    assert metadata == {"experiment": "roundtrip"}

    for name, value in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value, rtol=0, atol=0)

    rgb = torch.rand(1, 3, 128, 128)
    mask = quadrilateral_mask()

    with torch.no_grad():
        expected = model(rgb, mask)
        actual = loaded(rgb, mask)

    for first, second in zip(expected, actual, strict=True):
        torch.testing.assert_close(first, second, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_two_finite_optimizer_steps_include_coordinate_composition(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA runtime required")

    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(63)

    try:
        model = small_model().to(device).train()
        rgb = torch.rand(2, 3, 128, 128, device=device)
        mask = quadrilateral_mask().bool().expand(2, -1, -1, -1).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        initial = model.residual.field.weight.detach().clone()

        for _ in range(2):
            optimizer.zero_grad()
            field = model.training_predictions(rgb, mask)[0]
            loss = (field[:, :2] - model.material).square().mean()
            loss = loss + field[:, 2:].square().mean()
            assert torch.isfinite(loss)
            loss.backward()
            gradients = [
                parameter.grad
                for parameter in model.parameters()
                if parameter.grad is not None
            ]
            assert gradients
            assert all(torch.isfinite(gradient).all() for gradient in gradients)
            optimizer.step()

        assert not torch.equal(initial, model.residual.field.weight)
    finally:
        torch.use_deterministic_algorithms(previous)

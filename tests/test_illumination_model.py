import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oneshotscan.lighting.illumination_model import (
    DATA_SCHEMA,
    IlluminationUNet,
    LightingModelConfig,
    LightingPairs,
    corrected_pixels,
    envelope_prior,
    predict_lighting_field,
    lighting_loss,
    load_lighting_checkpoint,
    load_lighting_manifest,
    save_lighting_checkpoint,
    to_linear,
    to_srgb,
    train_lighting,
)


def test_lighting_unet_is_small_and_outputs_only_a_bounded_field():
    model = IlluminationUNet(LightingModelConfig(channels=4)).eval()
    field = model(torch.rand(2, 3, 32, 40))

    assert field.shape == (2, 3, 32, 40)
    assert field.min() >= model.config.minimum_light and field.max() <= 1
    assert sum(p.numel() for p in IlluminationUNet().parameters()) < 1_000_000

    with pytest.raises(ValueError, match="multiples of eight"):
        model(torch.rand(1, 3, 33, 40))

    with pytest.raises(ValueError, match="integer"):
        LightingModelConfig(channels=4.5)


def test_exact_lighting_has_zero_loss_and_preserves_known_colored_ink():
    config = LightingModelConfig(channels=4)
    albedo = torch.rand(2, 3, 32, 40) * 0.8 + 0.02
    light = torch.full_like(albedo, 0.5)
    image = to_srgb(albedo * light)
    mask = torch.ones(2, 32, 40, dtype=torch.bool)
    loss, values = lighting_loss(light, light, image, albedo, mask, config)
    corrected, gain = corrected_pixels(image, light, config)
    white = ((config.paper_white + 0.055) / 1.055) ** 2.4

    assert float(loss) < 1e-6
    assert values["log_illumination"] == 0
    torch.testing.assert_close(corrected, to_srgb(albedo * white), atol=3e-7, rtol=1e-5)
    torch.testing.assert_close(
        corrected, to_srgb(to_linear(image) * gain), atol=0, rtol=0
    )
    assert gain.max() <= config.max_gain


def test_black_pixels_have_finite_loss_gradients_and_empty_masks_are_safe():
    model = IlluminationUNet(LightingModelConfig(channels=4))
    image = torch.zeros(1, 3, 32, 40)
    light = torch.full_like(image, 0.3)
    albedo = torch.zeros_like(image)
    mask = torch.ones(1, 32, 40, dtype=torch.bool)
    loss, values = lighting_loss(model(image), light, image, albedo, mask, model.config)
    loss.backward()

    assert all(np.isfinite(value) for value in values.values())
    assert torch.isfinite(model.head.weight.grad).all()
    assert model.head.bias.grad.abs().sum() > 0
    empty, _ = lighting_loss(
        model(image), light, image, albedo, torch.zeros_like(mask), model.config
    )
    assert float(empty) == 0

    with pytest.raises(ValueError, match="BHW"):
        lighting_loss(model(image), light, image, albedo, mask[..., None], model.config)


def test_lighting_checkpoint_has_strict_separate_schema(tmp_path):
    model = IlluminationUNet(LightingModelConfig(channels=4)).eval()
    path = tmp_path / "lighting.pt"
    save_lighting_checkpoint(path, model, {"purpose": "numerical contract; no fitting"})
    recovered, metadata = load_lighting_checkpoint(path)
    pixels = torch.rand(1, 3, 32, 40)

    torch.testing.assert_close(recovered(pixels), model(pixels), atol=0, rtol=0)
    assert metadata["purpose"].startswith("numerical")
    assert not (tmp_path / "lighting.tmp").exists()
    torch.save({"schema": "another-model"}, path)

    with pytest.raises(ValueError, match="explicit lighting"):
        load_lighting_checkpoint(path)


def test_unapproved_data_rejected_before_training_runtime(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"schema": DATA_SCHEMA, "source_dataset": "another-dataset"})
    )

    with pytest.raises(ValueError, match="restricted to prepared UVDoc"):
        train_lighting(manifest, tmp_path / "must-not-exist")

    assert not (tmp_path / "must-not-exist").exists()


def test_real_prepared_rgb_validity_png_becomes_binary_bhw_without_fitting():
    manifest_path = (
        Path(__file__).resolve().parents[1] / "data/uvdoc-illumination-v1/manifest.json"
    )

    if not manifest_path.is_file():
        pytest.skip("UVDoc illumination subset is not installed")

    manifest = load_lighting_manifest(manifest_path)
    dataset = LightingPairs(manifest_path, manifest, "validation")
    image, truth, albedo, valid = dataset.batch([(0, 0), (1, 1)], torch.device("cpu"))

    assert image.shape == (2, 3, 320, 224)
    assert valid.shape == (2, 320, 224) and valid.dtype == torch.bool
    assert valid.sum() > 100000
    # Validate every held-out texture, including white pixels whose area
    # interpolation previously exceeded one by float32 roundoff.
    for index in range(len(dataset.textures)):
        pixels, light, texture, present = dataset.pair(
            index % len(dataset.samples), index
        )

        assert pixels.min() >= 0 and pixels.max() <= 1
        assert texture.min() >= 0 and texture.max() <= 1
        assert present.ndim == 2

    model = IlluminationUNet(LightingModelConfig(channels=4))
    loss, _ = lighting_loss(model(image), truth, image, albedo, valid, model.config)
    assert torch.isfinite(loss)


@pytest.mark.parametrize("architecture", ["direct", "residual-envelope"])
def test_actual_deterministic_cuda_lighting_backward(architecture):
    if not torch.cuda.is_available():
        pytest.skip("CUDA runtime required")

    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        model = IlluminationUNet(
            LightingModelConfig(channels=4, architecture=architecture)
        ).cuda()
        albedo = torch.full((1, 3, 32, 40), 0.8, device="cuda")
        albedo[:, :, 10:12, 6:32] = 0.08
        light = torch.full_like(albedo, 0.4)
        image = to_srgb(albedo * light)
        mask = torch.ones(1, 32, 40, device="cuda", dtype=torch.bool)
        loss, _ = lighting_loss(
            predict_lighting_field(model, image, mask),
            light,
            image,
            albedo,
            mask,
            model.config,
        )
        loss.backward()

        assert torch.isfinite(model.head.weight.grad).all()
        assert model.head.bias.grad.abs().sum() > 0
    finally:
        torch.use_deterministic_algorithms(previous)


def test_zero_residual_matches_observed_envelope_and_has_learnable_gradients():
    config = LightingModelConfig(channels=4, architecture="residual-envelope")
    model = IlluminationUNet(config)
    image = torch.full((2, 3, 32, 40), 0.65)
    image[:, :, 10:12, 8:30] = 0.15
    valid = torch.ones(2, 32, 40, dtype=torch.bool)
    prior, support = envelope_prior(image, valid, config)
    prediction = model(image, prior, support)

    assert support.min() > 0

    torch.testing.assert_close(prediction, prior, rtol=0, atol=0)
    corrected, _ = corrected_pixels(image, prediction, config)

    from oneshotscan.lighting.illumination import normalize_illumination

    for pixels, actual in zip(image.numpy(), corrected.detach().numpy(), strict=True):
        expected = normalize_illumination(pixels.transpose(1, 2, 0)).image
        np.testing.assert_allclose(actual.transpose(1, 2, 0), expected, atol=3e-7)

    truth = (prior * 0.9).clamp(config.minimum_light, 1)
    albedo = to_linear(image) / truth
    loss, _ = lighting_loss(prediction, truth, image, albedo, valid, config)
    loss.backward()

    assert model.head.bias.grad.abs().sum() > 0
    assert torch.isfinite(model.head.weight.grad).all()

    with pytest.raises(ValueError, match="matching prior"):
        model(image)


def test_residual_cannot_modify_unsupported_pixels_and_checkpoints_are_strict(tmp_path):
    config = LightingModelConfig(channels=4, architecture="residual-envelope")
    model = IlluminationUNet(config).eval()
    image = torch.full((1, 3, 32, 40), 0.4)
    prior = torch.full_like(image, 0.3)
    support = torch.zeros(1, 1, 32, 40)

    with torch.no_grad():
        model.head.bias.fill_(2)

    torch.testing.assert_close(model(image, prior, support), prior, rtol=0, atol=0)
    path = tmp_path / "residual.pt"
    save_lighting_checkpoint(path, model, {"role": "functional contract only"})
    recovered, _ = load_lighting_checkpoint(path)

    assert recovered.config.architecture == "residual-envelope"
    torch.testing.assert_close(recovered(image, prior, support), prior, rtol=0, atol=0)

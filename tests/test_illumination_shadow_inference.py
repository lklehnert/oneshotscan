import json

import numpy as np
from PIL import Image
import pytest
import torch

from oneshotscan.lighting.illumination import linear_to_srgb, srgb_to_linear
from oneshotscan.lighting.illumination_shadow import ShadowFieldConfig
from oneshotscan.lighting.illumination_shadow_inference import (
    normalize_with_shadow,
    save_shadow_correction,
)


class ConstantField(torch.nn.Module):
    def __init__(self, space):
        super().__init__()
        self.parameter = torch.nn.Parameter(torch.zeros(()))
        self.config = ShadowFieldConfig(correction_space=space, max_gain=8)

    def forward(self, image, prior, support):
        return torch.full_like(image, 0.3)


@pytest.mark.parametrize("space", ["linear", "encoded"])
def test_shadow_inference_preserves_geometry_source_and_invalid_pixels(
    space, monkeypatch
):
    monkeypatch.setattr(
        "oneshotscan.lighting.illumination_shadow_inference.shadow_prior",
        lambda image, valid: (torch.full_like(image, 0.3), valid[:, None].float()),
    )
    image = np.random.default_rng(3).random((48, 32, 3), dtype=np.float32) * 0.25
    original = image.copy()
    valid = np.ones(image.shape[:2], dtype=bool)
    valid[-5:] = False
    result = normalize_with_shadow(image, valid, ConstantField(space))
    expected = (
        np.clip(image * result.gain, 0, 1)
        if space == "encoded"
        else linear_to_srgb(srgb_to_linear(image) * result.gain)
    )
    expected[~valid] = image[~valid]

    np.testing.assert_array_equal(image, original)
    np.testing.assert_allclose(result.image, expected, atol=1e-6)
    np.testing.assert_array_equal(result.image[~valid], image[~valid])
    assert result.image.shape == result.field.shape == original.shape
    assert not result.diagnostics["content_generation"]
    assert not result.diagnostics["geometry_changed"]


def test_saved_shadow_layer_and_gains_are_reproducible_and_explicit(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "oneshotscan.lighting.illumination_shadow_inference.shadow_prior",
        lambda image, valid: (torch.full_like(image, 0.3), valid[:, None].float()),
    )
    image = np.full((40, 32, 3), 0.15, dtype=np.float32)
    valid = np.ones(image.shape[:2], dtype=bool)
    result = normalize_with_shadow(image, valid, ConstantField("encoded"))
    output = tmp_path / "correction"
    save_shadow_correction(output, result)

    with np.load(output / "illumination.npz", allow_pickle=False) as arrays:
        assert str(arrays["field_space"]) == "encoded"
        corrected = np.rint(np.clip(image * arrays["gain_rgb"], 0, 1) * 255).astype(
            np.uint8
        )

    np.testing.assert_array_equal(
        np.asarray(Image.open(output / "corrected.png")), corrected
    )
    np.testing.assert_array_equal(
        np.asarray(Image.open(output / "illumination.png")), 76
    )
    assert (
        json.loads((output / "illumination.json").read_text())["correction_space"]
        == "encoded"
    )

    with pytest.raises(FileExistsError, match="new or verified empty"):
        save_shadow_correction(output, result)

    with pytest.raises(ValueError, match="visible valid pixels"):
        normalize_with_shadow(image, np.zeros_like(valid), ConstantField("encoded"))


def test_standard_cli_dispatches_shadow_checkpoint_and_preserves_raw_scan(tmp_path):
    from oneshotscan.cli import main
    from oneshotscan.data.io import read_rgb, write_rgb
    from oneshotscan.lighting.illumination_shadow import (
        ShadowFieldUNet,
        save_shadow_checkpoint,
    )

    model = ShadowFieldUNet(
        ShadowFieldConfig(
            channels=4, detail_channels=4, correction_space="encoded", max_gain=8
        )
    )
    checkpoint = tmp_path / "shadow.pt"
    save_shadow_checkpoint(checkpoint, model, {"purpose": "functional contract"})
    source = tmp_path / "source.png"
    write_rgb(source, np.full((64, 48, 3), 0.5, dtype=np.float32))
    before = source.read_bytes()
    output = tmp_path / "lighting"
    main(
        [
            "normalize-illumination",
            "--image",
            str(source),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(output),
            "--max-gain",
            "4",
        ]
    )
    report = json.loads((output / "illumination.json").read_text())

    assert report["backend"] == "two-scale-unet"
    assert report["correction_space"] == "encoded"
    assert report["config"]["max_gain"] == 4
    assert source.read_bytes() == before

    with np.load(output / "illumination.npz") as arrays:
        reproduced = np.clip(read_rgb(source) * arrays["gain_rgb"], 0, 1)

    expected = np.rint(reproduced * 255).astype(np.uint8)
    np.testing.assert_array_equal(
        np.asarray(Image.open(output / "corrected.png")), expected
    )


def test_native_detail_inference_preserves_odd_source_dimensions_and_pixel_scale():
    import cv2
    import torch
    from oneshotscan.lighting.illumination_native import (
        NativeShadowConfig,
        NativeShadowUNet,
    )
    from oneshotscan.lighting.illumination_shadow import shadow_prior

    model = NativeShadowUNet(
        NativeShadowConfig(
            channels=4,
            detail_channels=4,
            refiner_channels=4,
            correction_space="encoded",
            max_gain=8,
        )
    ).eval()
    source = np.random.default_rng(42).uniform(0.2, 0.8, (63, 47, 3)).astype(np.float32)
    valid = np.ones((63, 47), dtype=bool)
    valid[15:20, 15:20] = False
    original = source.copy()
    padded = cv2.copyMakeBorder(source, 0, 1, 0, 1, cv2.BORDER_REPLICATE)
    tensor = torch.from_numpy(padded.transpose(2, 0, 1).copy())[None]
    present = torch.from_numpy(np.pad(valid, ((0, 1), (0, 1))))[None]

    with torch.no_grad():
        prior, support = shadow_prior(tensor, present)
        expected = model(tensor, prior, support)[0].numpy().transpose(1, 2, 0)[:63, :47]

    result = normalize_with_shadow(source, valid, model)

    np.testing.assert_array_equal(result.field, expected)
    np.testing.assert_array_equal(source, original)
    np.testing.assert_array_equal(result.image[~valid], source[~valid])
    assert result.image.shape == source.shape
    assert result.diagnostics["field_resolution_hw"] == [64, 48]
    assert result.diagnostics["native_detail"]
    assert not result.diagnostics["source_rescaled"]

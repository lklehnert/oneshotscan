import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oneshotscan.cli import main, parser
from oneshotscan.data.io import read_rgb, write_rgb
from oneshotscan.lighting.illumination import (
    linear_to_srgb,
    normalize_illumination,
    normalize_scan_file,
    srgb_to_linear,
)
from oneshotscan.lighting.illumination_inference import normalize_with_unet
from oneshotscan.lighting.illumination_model import (
    IlluminationUNet,
    LightingModelConfig,
    save_lighting_checkpoint,
)


def scan_fixture():
    y, x = np.mgrid[:101, :75]
    paper = 0.45 + 0.3 * x / 74
    image = np.repeat(paper[..., None], 3, axis=-1).astype(np.float32)
    image[20:22, 10:60] *= 0.2
    image[40:42, 10:60] *= np.array([0.1, 0.3, 0.7])
    valid = np.ones((101, 75), dtype=bool)
    valid[:3] = False
    return image, valid


def model_fixture():
    return IlluminationUNet(
        LightingModelConfig(channels=4, architecture="residual-envelope")
    ).eval()


def test_zero_residual_keeps_native_resolution_and_matches_classical_baseline():
    image, valid = scan_fixture()
    original = image.copy()
    result = normalize_with_unet(image, valid, model_fixture())
    baseline = normalize_illumination(image, valid)

    assert result.image.shape == image.shape
    np.testing.assert_allclose(result.image, baseline.image, atol=3e-7)
    np.testing.assert_array_equal(image, original)
    np.testing.assert_array_equal(result.valid, valid)
    np.testing.assert_array_equal(result.image[~valid], image[~valid])
    assert result.diagnostics["backend"] == "unet"
    assert result.diagnostics["geometry_changed"] is False
    assert result.diagnostics["content_generation"] is False


def test_nonzero_unet_residual_changes_only_the_field_with_exact_gain_audit():
    image, valid = scan_fixture()
    model = model_fixture()

    with torch.no_grad():
        model.head.bias.fill_(-0.4)

    result = normalize_with_unet(image, valid, model, max_gain=4)
    reproduced = linear_to_srgb(srgb_to_linear(image) * result.gain)
    reproduced[~valid | (result.confidence == 0)] = image[
        ~valid | (result.confidence == 0)
    ]

    np.testing.assert_array_equal(result.image, reproduced)
    assert result.gain.max() <= 4
    assert np.mean(np.abs(result.image - image)) > 0.05
    np.testing.assert_array_equal(result.gain[~valid], 1)


def test_unet_file_bundle_preserves_original_and_reproduces_saved_pixels(tmp_path):
    image, valid = scan_fixture()
    source = tmp_path / "scan.png"
    mask = tmp_path / "valid.png"
    checkpoint = tmp_path / "unet.pt"
    output = tmp_path / "photometric"
    write_rgb(source, image)
    write_rgb(mask, valid.astype(np.float32))
    save_lighting_checkpoint(
        checkpoint, model_fixture(), {"purpose": "functional test"}
    )
    original_bytes = source.read_bytes()
    report = normalize_scan_file(
        source, output, valid_path=mask, checkpoint_path=checkpoint
    )

    with np.load(output / "illumination.npz") as fields:
        reproduced = linear_to_srgb(
            srgb_to_linear(read_rgb(source)) * fields["gain_linear_rgb"]
        )
        unchanged = ~fields["valid"] | (fields["confidence"] == 0)
        reproduced[unchanged] = read_rgb(source)[unchanged]

    expected = tmp_path / "reproduced.png"
    write_rgb(expected, reproduced)

    assert (output / "corrected.png").read_bytes() == expected.read_bytes()
    assert source.read_bytes() == original_bytes
    assert report["checkpoint_sha256"]
    assert report["backend"] == "unet"

    with pytest.raises(FileExistsError):
        normalize_scan_file(source, output, checkpoint_path=checkpoint)


def test_cli_requires_normalization_when_a_checkpoint_is_supplied():
    arguments = parser().parse_args(
        [
            "normalize-illumination",
            "--image",
            "scan.png",
            "--output",
            "new",
            "--checkpoint",
            "unet.pt",
        ]
    )

    assert arguments.checkpoint == "unet.pt"

    with pytest.raises(SystemExit) as raised:
        main(
            [
                "infer-uvdoc",
                "--checkpoint",
                "missing.pt",
                "--image",
                "missing.png",
                "--source",
                "missing.png",
                "--output",
                "unused",
                "--canonical-orientation",
                "--illumination-checkpoint",
                "unet.pt",
            ]
        )

    assert raised.value.code == 2

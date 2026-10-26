import hashlib
import json

import cv2
import numpy as np
import pytest

from oneshotscan.cli import main, parser
from oneshotscan.data.io import read_rgb, write_rgb
from oneshotscan.lighting.illumination import (
    IlluminationConfig,
    linear_to_srgb,
    normalize_illumination,
    normalize_scan_file,
    srgb_to_linear,
)


def physical_page():
    height, width = 320, 240
    y, x = np.mgrid[:height, :width]
    reflectance = np.full((height, width, 3), 0.8, dtype=np.float32)

    for row in range(35, 285, 20):
        cv2.putText(
            reflectance,
            "Text 0123",
            (20, row),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0.08, 0.08, 0.08),
            1,
            cv2.LINE_8,
        )

    reflectance[80:84, 100:104] = [0.65, 0.08, 0.04]
    reflectance[120:124, 100:104] = [0.05, 0.5, 0.12]
    illumination = (0.45 + 0.45 * x / width) * np.where(y < 160, 0.35, 1.0)
    image = linear_to_srgb(reflectance * illumination[..., None])
    target_white = float(srgb_to_linear(np.full((1, 1), 0.97))[0, 0])
    target = linear_to_srgb(reflectance * (target_white / 0.8))
    return image, target, reflectance, illumination


def test_transfer_functions_are_finite_and_round_trip():
    image = np.linspace(0, 1, 300, dtype=np.float32).reshape(10, 10, 3)
    np.testing.assert_allclose(linear_to_srgb(srgb_to_linear(image)), image, atol=2e-7)

    with pytest.raises(ValueError, match="nonnegative"):
        linear_to_srgb(np.full((5, 5, 3), -0.1))


def test_known_gradient_and_hard_shadow_are_removed_without_erasing_ink():
    image, target, reflectance, _ = physical_page()
    original = image.copy()
    result = normalize_illumination(image)
    comparable = np.ones(image.shape[:2], dtype=bool)
    comparable[154:166] = False
    paper = comparable & (reflectance.min(axis=-1) > 0.7)
    ink = comparable & (reflectance.max(axis=-1) < 0.1)
    before = np.mean(np.abs(image[comparable] - target[comparable]))
    after = np.mean(np.abs(result.image[comparable] - target[comparable]))

    assert after < before * 0.12
    assert np.std(result.image[paper]) < 0.015
    assert np.mean(np.abs(result.image[ink] - target[ink])) < 0.03
    assert result.image[paper].mean() - result.image[ink].mean() > 0.55
    np.testing.assert_array_equal(image, original)
    np.testing.assert_array_equal(normalize_illumination(image).image, result.image)
    np.testing.assert_allclose(
        result.image,
        linear_to_srgb(srgb_to_linear(image) * result.gain),
        atol=1e-7,
    )
    assert not result.diagnostics["content_generation"]
    assert not result.diagnostics["geometry_changed"]


def test_small_colored_print_preserves_rgb_against_known_reflectance():
    image, target, _, _ = physical_page()
    result = normalize_illumination(image)

    for region in (np.s_[80:84, 100:104], np.s_[120:124, 100:104]):
        np.testing.assert_allclose(result.image[region], target[region], atol=0.035)


def test_large_graphics_and_empty_or_dark_inputs_fail_conservatively():
    image = np.full((240, 240, 3), 0.65, dtype=np.float32)
    image[50:190, 50:190] = [0.6, 0.06, 0.02]
    result = normalize_illumination(image)

    assert result.confidence[120, 120] == 0
    np.testing.assert_array_equal(result.image[120, 120], image[120, 120])
    assert result.limited[120, 120]

    for valid in (None, np.zeros((240, 240), dtype=bool)):
        black = np.zeros_like(image)
        result = normalize_illumination(black, valid)

        assert result.diagnostics["status"] == "insufficient_paper_support"
        assert not result.confidence.any()
        np.testing.assert_array_equal(result.image, black)


def test_invalid_fill_is_unchanged_and_cannot_supply_brightness_evidence():
    image = np.full((160, 160, 3), 0.45, dtype=np.float32)
    valid = np.zeros((160, 160), dtype=bool)
    valid[20:140, 20:140] = True
    image[~valid] = [1, 0, 1]
    original_mask = valid.copy()
    result = normalize_illumination(image, valid)

    np.testing.assert_array_equal(result.image[~valid], image[~valid])
    assert not result.paper_support[~valid].any()
    assert not result.confidence[~valid].any()
    np.testing.assert_array_equal(valid, original_mask)
    np.testing.assert_allclose(result.image[valid], 0.97, atol=2e-6)


def test_gain_cap_clipping_masks_and_validation_are_explicit():
    image = np.full((50, 50, 3), 0.25, dtype=np.float32)
    image[10, 10] = 1
    image[15, 15] = 0
    result = normalize_illumination(image, config=IlluminationConfig(max_gain=2))

    assert result.gain.max() <= 2
    assert result.sensor_clipping[10, 10] and result.sensor_clipping[15, 15]
    assert result.limited.all()
    assert np.isfinite(result.image).all()

    for kwargs in ({"max_gain": 0}, {"paper_white": 1}, {"max_gain": np.nan}):
        with pytest.raises(ValueError, match="Illumination settings"):
            IlluminationConfig(**kwargs)

    with pytest.raises(ValueError, match="binary mask"):
        normalize_illumination(image, np.full((50, 50), 0.2))

    with pytest.raises(ValueError, match="at least 5x5"):
        normalize_illumination(np.zeros((4, 4, 3), dtype=np.float32))


def test_cli_writes_separate_reproducible_outputs_and_keeps_source_bytes(
    tmp_path, capsys
):
    image, _, _, _ = physical_page()
    source = tmp_path / "restored.png"
    mask = tmp_path / "valid.png"
    write_rgb(source, image)
    write_rgb(mask, np.ones(image.shape[:2], dtype=np.float32))
    before = source.read_bytes()
    output = tmp_path / "photometric"
    assert (
        main(
            [
                "normalize-illumination",
                "--image",
                str(source),
                "--valid",
                str(mask),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert source.read_bytes() == before
    report = json.loads((output / "illumination.json").read_text())
    assert report["input_sha256"] == hashlib.sha256(before).hexdigest()

    with np.load(output / "illumination.npz", allow_pickle=False) as arrays:
        expected = linear_to_srgb(
            srgb_to_linear(read_rgb(source)) * arrays["gain_linear_rgb"]
        )

    np.testing.assert_array_equal(
        np.rint(read_rgb(output / "corrected.png") * 255).astype(np.uint8),
        np.rint(expected * 255).astype(np.uint8),
    )
    assert {p.name for p in output.iterdir()} == {
        "corrected.png",
        "illumination.png",
        "confidence.png",
        "paper-support.png",
        "correction-limited.png",
        "sensor-clipping.png",
        "illumination.npz",
        "illumination.json",
    }

    with pytest.raises(FileExistsError, match="new or verified empty"):
        normalize_scan_file(source, output)

    arguments = parser().parse_args(
        [
            "infer-uvdoc",
            "--checkpoint",
            "unused",
            "--image",
            "unused",
            "--source",
            "unused",
            "--output",
            "unused",
            "--normalize-illumination",
        ]
    )
    assert arguments.normalize_illumination
    assert arguments.illumination_max_gain == 8

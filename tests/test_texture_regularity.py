"""Controls for the new non-ML texture-objective screening experiment."""

import cv2
import numpy as np
import pytest

from oneshotscan.evaluation.photo_geometry import unit_lattice
from oneshotscan.evaluation.texture_screen import (
    deformation_directions,
    sample_photo,
    summarize,
)
from oneshotscan.geometry.texture_regularity import (
    compare_fixed_texture_support,
    texture_regularity,
)


def text_image():
    image = np.full((256, 240, 3), 0.95, dtype=np.float32)

    for row in range(25, 250, 22):
        cv2.putText(
            image,
            "Repeated words 123",
            (5, row),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0.1, 0.1, 0.1),
            1,
            cv2.LINE_AA,
        )

    return image


def test_identical_fixed_support_has_zero_difference():
    reference = texture_regularity(text_image())
    comparison = compare_fixed_texture_support(reference, reference)

    # The fixture includes a blank right margin; retain that unsupported region.
    assert 0.5 < reference["supported_fraction"] < 1
    assert comparison["fixed_patch_count"] == int(reference["supported"].sum())
    assert comparison["contrast_guard_passed"]
    assert comparison["rank_delta"] == 0
    assert comparison["coherence_delta"] == 0
    assert comparison["minimum_contrast_ratio"] == 1


def test_constant_input_has_no_texture_support():
    result = texture_regularity(np.full((80, 90, 3), 0.8, dtype=np.float32))

    assert result["rank_ratio"] is None
    assert result["gradient_coherence"] is None
    assert not result["supported"].any()

    with pytest.raises(ValueError, match="no usable texture"):
        compare_fixed_texture_support(result, result)


def test_blank_and_contrast_loss_do_not_pass_contrast_guard():
    image = text_image()
    reference = texture_regularity(image)

    for candidate in (np.full_like(image, 0.8), 0.5 * image + 0.25):
        result = texture_regularity(candidate, centers=reference["centers_xy"])
        comparison = compare_fixed_texture_support(reference, result)
        assert not comparison["contrast_guard_passed"]


def test_different_patch_locations_rejected():
    image = text_image()
    reference = texture_regularity(image)
    candidate = texture_regularity(image, centers=np.array([[70, 70]]))

    with pytest.raises(ValueError, match="same fixed"):
        compare_fixed_texture_support(reference, candidate)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((80, 90), dtype=np.float32),
        np.zeros((80, 90, 3), dtype=np.uint8),
        np.full((80, 90, 3), np.nan, dtype=np.float32),
        np.full((80, 90, 3), 1.1, dtype=np.float32),
        np.zeros((20, 90, 3), dtype=np.float32),
    ],
)
def test_invalid_image(image):
    with pytest.raises(ValueError, match="finite float RGB"):
        texture_regularity(image)


@pytest.mark.parametrize("size", [15, 17, 300, 48.0])
def test_invalid_patch_size(size):
    with pytest.raises(ValueError, match="Patch size"):
        texture_regularity(text_image(), patch_size=size)


@pytest.mark.parametrize("centers", [[], [[0, 0]], [[1000, 50]], [[np.nan, 40]]])
def test_invalid_centers(centers):
    with pytest.raises(ValueError, match="Patch centers"):
        texture_regularity(text_image(), centers=centers)


def test_perturbations_are_boundary_preserving_and_native_amplitude_normalized():
    uv = unit_lattice((61, 45))

    for direction in deformation_directions(uv).values():
        np.testing.assert_array_equal(direction[[0, -1]], 0)
        np.testing.assert_array_equal(direction[:, [0, -1]], 0)
        assert np.linalg.norm(direction, axis=-1).max() == pytest.approx(1)


def test_photo_sampling_rejects_out_of_source_support():
    image = text_image()
    mapping = unit_lattice((40, 30)) * np.array([239, 255])
    result = sample_photo(image, mapping)
    assert result.shape == (40, 30, 3)
    mapping[5, 5, 0] = -1

    with pytest.raises(ValueError, match="source-frame support"):
        sample_photo(image, mapping)


def test_summary_retains_failed_or_guarded_candidates_outside_scored_count():
    comparison = {
        "status": "ok",
        "contrast_guard_passed": True,
        "amplitude_source_px": 2.0,
        "rank_delta": -0.1,
        "coherence_delta": 0.1,
    }
    guarded = dict(comparison, contrast_guard_passed=False)
    records = [
        {
            "status": "ok",
            "comparisons": [comparison, guarded, {"status": "unsupported"}],
        },
        {"status": "unsupported"},
    ]
    result = summarize(records)["2.0"]

    assert result["supported_perturbations"] == 1
    assert result["correct_map_preferred_by_rank_fraction"] == 0
    assert result["correct_map_preferred_by_coherence_fraction"] == 0

"""Controls for the fresh fully heuristic repeated-shape cue extractor."""

import cv2
import numpy as np
import pytest

from oneshotscan.geometry.repeated_motifs import (
    MotifMatch,
    PrintedMotif,
    affine_cycle_rms,
    detect_printed_motifs,
    match_repeated_motifs,
    register_motif_pair,
    source_affine,
)


def motif_fixture(center=(30.0, 30.0), transform=None):
    patch = np.zeros((48, 48), dtype=np.float32)
    cv2.putText(patch, "R", (9, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1.0, 2, cv2.LINE_AA)
    patch = cv2.GaussianBlur(patch, (0, 0), 0.7)
    descriptor = cv2.resize(patch, (16, 16), interpolation=cv2.INTER_AREA).ravel()
    descriptor /= np.linalg.norm(descriptor)
    transform = np.eye(3) if transform is None else transform
    return PrintedMotif(np.array(center), transform, patch, descriptor, 1)


def test_identity_registration_and_cycle():
    motif = motif_fixture()
    forward, reverse, correlation, residual = register_motif_pair(motif, motif)

    np.testing.assert_allclose(forward, np.eye(3), atol=1e-5)
    np.testing.assert_allclose(reverse, np.eye(3), atol=1e-5)
    assert correlation > 0.9999
    assert residual < 1e-4
    assert affine_cycle_rms(np.eye(3)) == 0


def test_ecc_direction_matches_template_to_input_affine():
    first = motif_fixture()
    second = motif_fixture()
    expected = np.array([[1.03, 0.08, -1.2], [-0.035, 0.98, 1.1], [0, 0, 1.0]])
    second.patch = cv2.warpAffine(first.patch, expected[:2], (48, 48))
    forward, reverse, correlation, residual = register_motif_pair(first, second)

    assert correlation > 0.99
    assert affine_cycle_rms(np.linalg.inv(expected) @ forward) < 0.15
    assert affine_cycle_rms(reverse @ expected) < 0.15
    assert residual < 0.2


def test_three_instance_consistency_and_source_transform():
    motifs = [motif_fixture((40.0 + 60 * index, 40.0)) for index in range(3)]
    matches, diagnostics = match_repeated_motifs(motifs)

    assert diagnostics["registered_pairs"] == 3
    assert diagnostics["cyclic_pairs"] == 3
    assert not diagnostics["uses_learned_weights"]
    assert not diagnostics["uses_ocr"]
    assert not diagnostics["uses_reference_document"]

    for match in matches:
        assert match.triangle_cycles == 1
        assert match.triangle_cycle_rms < 1e-4


def test_normalized_cycle_consistency_cannot_identify_font_scale():
    first = motif_fixture((30.0, 30.0))
    scale = np.diag([2.0, 2.0, 1.0])
    second = motif_fixture((90.0, 30.0), scale)
    third = motif_fixture((150.0, 30.0))
    matches, diagnostics = match_repeated_motifs([first, second, third])

    # A scale difference between repeated printed shapes survives perfect cycles.
    assert diagnostics["cyclic_pairs"] == 3
    match = next(match for match in matches if (match.first, match.second) == (0, 1))
    transform = source_affine(first, second, match)
    np.testing.assert_allclose(transform[:2, :2], np.eye(2) * 2, atol=1e-5)


def test_source_transform_keeps_pixel_center_and_crop_conventions():
    first_transform = np.array([[0.5, 0, 13], [0, 0.8, 21], [0, 0, 1.0]])
    second_transform = np.array([[0.7, 0, 87], [0, 0.9, 34], [0, 0, 1.0]])
    first = motif_fixture(transform=first_transform)
    second = motif_fixture(transform=second_transform)
    forward = np.array([[1.0, 0.1, 2], [0.02, 1, -1], [0, 0, 1.0]])
    match = MotifMatch(0, 1, forward, np.linalg.inv(forward), 1.0, 0.0)
    actual = source_affine(first, second, match)
    points = np.array([[12, 14, 1.0], [29, 31, 1.0]])
    source_first = points @ first_transform.T
    expected_second = points @ forward.T @ second_transform.T

    np.testing.assert_allclose(source_first @ actual.T, expected_second)


def test_native_detector_finds_repeated_printed_components():
    image = np.full((220, 350, 3), 0.95, dtype=np.float32)

    for row in (55, 115, 175):
        cv2.putText(
            image,
            "REPEAT REPEAT",
            (15, row),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0.05, 0.05, 0.05),
            2,
            cv2.LINE_AA,
        )

    motifs = detect_printed_motifs(image)
    assert len(motifs) >= 20
    assert all(motif.patch.shape == (48, 48) for motif in motifs)
    assert all(np.isfinite(motif.descriptor).all() for motif in motifs)
    assert all(np.linalg.det(motif.patch_to_source) > 0 for motif in motifs)


def test_few_motifs_do_not_fabricate_matches():
    matches, diagnostics = match_repeated_motifs([motif_fixture()])
    assert matches == []
    assert diagnostics["registered_pairs"] == 0


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((80, 80), dtype=np.float32),
        np.full((80, 80, 3), np.nan, dtype=np.float32),
        np.full((80, 80, 3), 2.0, dtype=np.float32),
        np.zeros((20, 80, 3), dtype=np.uint8),
    ],
)
def test_invalid_rgb_rejected(image):
    with pytest.raises(ValueError):
        detect_printed_motifs(image)


@pytest.mark.parametrize("neighbors,correlation", [(0, 0.97), (2, 1), (2, 0)])
def test_invalid_matching_settings(neighbors, correlation):
    with pytest.raises(ValueError):
        match_repeated_motifs([], neighbors=neighbors, minimum_correlation=correlation)

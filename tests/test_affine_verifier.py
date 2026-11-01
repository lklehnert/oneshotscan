"""Observed-image features, local evidence learning and safe checkpoint replay."""

import numpy as np
import pytest
import torch

from oneshotscan.geometry.affine_observations import (
    affine_relative_error,
    motif_context,
    observation_features,
)
from oneshotscan.geometry.affine_verifier import (
    AffineObservationVerifier,
    AffineVerifierConfig,
    load_affine_verifier,
    save_affine_verifier,
)
from oneshotscan.geometry.repeated_motifs import MotifMatch, PrintedMotif


def observation():
    y, x = np.mgrid[:120, :160]
    photo = np.stack((x / 160, y / 120, np.full_like(x, 0.5, dtype=float)), axis=-1)
    motifs = []

    for point in ([55.0, 60.0], [105.0, 60.0]):
        transform = np.eye(3)
        transform[:2, 2] = np.asarray(point) - 23.5
        ink = np.zeros((48, 48), dtype=np.float32)
        ink[15:32, 20:28] = 1
        motifs.append(PrintedMotif(np.asarray(point), transform, ink, np.ones(5), 0))

    match = MotifMatch(0, 1, np.eye(3), np.eye(3), 0.99, 0.02, 2, 0.03)
    return photo.astype(np.float32), motifs, [match]


def test_context_reads_source_rgb_in_the_measured_local_frame():
    photo, motifs, _ = observation()
    patch = motif_context(photo, motifs[0])
    assert patch.shape == (4, 48, 48)
    assert np.isfinite(patch).all()
    assert patch.min() >= 0
    assert patch.max() <= 1
    np.testing.assert_allclose(patch[0, :, 24], 56 / 160, atol=1e-6)
    np.testing.assert_allclose(patch[1, 24, :], 61 / 120, atol=1e-6)
    assert patch[3].max() > 0.9


def test_features_use_only_photo_and_observed_registration():
    photo, motifs, matches = observation()
    patches, metadata = observation_features(photo, motifs, matches)
    assert patches.shape == (1, 8, 48, 48)
    assert metadata.shape == (1, 20)
    np.testing.assert_array_equal(metadata[0, :4], [1, 0, 0, 1])
    np.testing.assert_allclose(metadata[0, -2:], [50 / 160, 0])
    assert metadata[0, 12] == pytest.approx(0.99)


def test_empty_observations_have_explicit_zero_batch_shapes():
    patches, metadata = observation_features(np.zeros((64, 64, 3)), [], [])
    assert patches.shape == (0, 8, 48, 48)
    assert metadata.shape == (0, 20)
    model = AffineObservationVerifier()
    assert model.probabilities(np.zeros((64, 64, 3)), [], []).shape == (0,)


def test_affine_error_preserves_rotations_and_detects_wrong_component_scale():
    expected = np.array([[1.2, 0.2], [-0.1, 0.8]])
    observed = expected @ np.array([[1.03, 0.01], [0.0, 0.98]])
    rotation = np.array([[0.0, -1.0], [1.0, 0.0]])
    measured = affine_relative_error(observed, expected)
    rotated = affine_relative_error(
        rotation @ observed @ rotation.T, rotation @ expected @ rotation.T
    )
    assert measured == pytest.approx(rotated)
    assert affine_relative_error(expected, expected) == pytest.approx(0)
    assert affine_relative_error(2 * expected, expected) == pytest.approx(1)


@pytest.mark.parametrize("bad", [np.zeros((2, 2)), np.full((2, 2), np.nan)])
def test_unsupported_annotation_matrix_is_rejected(bad):
    with pytest.raises(ValueError, match="nonsingular"):
        affine_relative_error(np.eye(2), bad)


def test_model_gradients_reach_context_and_decision_branches():
    torch.manual_seed(27)
    model = AffineObservationVerifier()
    patches = torch.rand(4, 8, 48, 48)
    metadata = torch.rand(4, 20)
    logits = model(patches, metadata)
    assert logits.shape == (4,)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, torch.tensor([0.0, 1.0, 0.0, 1.0])
    )
    loss.backward()

    for branch in (model.context, model.decision):
        assert all(parameter.grad is not None for parameter in branch.parameters())
        assert sum(parameter.grad.abs().sum() for parameter in branch.parameters()) > 0


def test_checkpoint_replays_measured_rgb_only_predictions(tmp_path):
    torch.manual_seed(31)
    model = AffineObservationVerifier().eval()
    photo, motifs, matches = observation()
    expected = model.probabilities(photo, motifs, matches)
    checkpoint = tmp_path / "verifier.pt"
    metadata = {"training_split": "train", "threshold": 0.8}
    save_affine_verifier(checkpoint, model, metadata)
    restored, receipt = load_affine_verifier(checkpoint)
    actual = restored.probabilities(photo, motifs, matches)
    np.testing.assert_array_equal(actual, expected)
    assert receipt == metadata


@pytest.mark.parametrize("size", [True, 7, 20, -8])
def test_model_width_configuration_is_validated(size):
    with pytest.raises(ValueError, match="widths"):
        AffineVerifierConfig(context_channels=size)


def test_registration_control_has_identical_weights_and_ignores_rgb_context():
    torch.manual_seed(43)
    original = AffineObservationVerifier()
    control = AffineObservationVerifier(AffineVerifierConfig(use_rgb_context=False))
    control.load_state_dict(original.state_dict())
    first = torch.rand(3, 8, 48, 48)
    second = torch.rand_like(first)
    metadata = torch.rand(3, 20)

    for name, parameter in original.state_dict().items():
        torch.testing.assert_close(
            control.state_dict()[name], parameter, rtol=0, atol=0
        )

    torch.testing.assert_close(
        control(first, metadata), control(second, metadata), rtol=0, atol=0
    )
    assert not torch.equal(original(first, metadata), original(second, metadata))
    control(first, metadata).sum().backward()
    assert all(parameter.grad is None for parameter in control.context.parameters())
    assert all(
        parameter.grad is not None for parameter in control.decision.parameters()
    )


def test_context_ablation_requires_an_explicit_boolean():
    with pytest.raises(ValueError, match="boolean"):
        AffineVerifierConfig(use_rgb_context=1)


def test_wrong_feature_frame_is_rejected():
    model = AffineObservationVerifier()

    with pytest.raises(ValueError, match="frame"):
        model(torch.zeros(2, 8, 32, 32), torch.zeros(2, 20))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_gradient_and_weights_only_checkpoint_replay(tmp_path):
    model = AffineObservationVerifier().cuda()
    patches = torch.rand(4, 8, 48, 48, device="cuda")
    metadata = torch.rand(4, 20, device="cuda")
    loss = model(patches, metadata).square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    checkpoint = tmp_path / "cuda-verifier.pt"
    save_affine_verifier(checkpoint, model, {"scope": "synthetic CUDA regression"})
    restored, _ = load_affine_verifier(checkpoint, device="cuda")

    with torch.inference_mode():
        torch.testing.assert_close(
            restored(patches, metadata), model(patches, metadata)
        )

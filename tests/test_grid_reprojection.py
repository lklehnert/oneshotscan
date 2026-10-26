import hashlib

import pytest

torch = pytest.importorskip("torch")

from oneshotscan.geometry.compact_grid import (
    CompactGridConfig,
    CompactGridNet,
    GRID_HW,
    SCHEMA,
    compact_grid_loss,
)
from oneshotscan.geometry.compact_grid_training import initialize_compact_training
from oneshotscan.geometry.grid_reprojection import (
    grid_reprojection_loss,
    grid_training_loss,
)


def fixture(device="cpu"):
    y, x = torch.meshgrid(
        torch.linspace(0, 1, 64, device=device),
        torch.linspace(0, 1, 64, device=device),
        indexing="ij",
    )
    image = torch.stack((x, y, (x + y) / 2, torch.ones_like(x)))[None]
    row, column = torch.meshgrid(
        torch.linspace(0.1, 0.9, GRID_HW[0], device=device),
        torch.linspace(0.1, 0.9, GRID_HW[1], device=device),
        indexing="ij",
    )
    target = torch.stack((column, row))[None]
    return image, target


def test_exact_geometry_has_zero_photometric_loss():
    image, target = fixture()
    predicted = target.clone().requires_grad_()
    loss = grid_reprojection_loss(image, predicted, target)
    loss.backward()

    assert loss.item() == 0
    torch.testing.assert_close(predicted.grad, torch.zeros_like(predicted))


def backward(device):
    image, target = fixture(device)
    image.requires_grad_()
    target.requires_grad_()
    predicted = target.detach().clone()
    predicted[:, 0] += 0.02
    predicted.requires_grad_()
    loss = grid_reprojection_loss(image, predicted, target)
    loss.backward()

    assert loss.item() > 0
    assert torch.isfinite(predicted.grad).all()
    assert predicted.grad[:, 0].sum() > 0
    assert image.grad is None
    assert target.grad is None
    return loss.detach(), predicted.grad.detach()


def test_shifted_geometry_receives_corrective_gradients_only_through_prediction():
    backward("cpu")


def test_constant_rgb_does_not_invent_geometric_evidence():
    image, target = fixture()
    image[:, :3] = 0.4
    predicted = (target + 0.03).requires_grad_()
    loss = grid_reprojection_loss(image, predicted, target)
    loss.backward()

    assert loss.item() < 1e-10
    assert predicted.grad.abs().max() < 1e-8


def test_target_mask_controls_support_and_prediction_cannot_hide_bad_samples():
    image, target = fixture()
    outside = target.clone()
    outside[:, 0] += 1.0
    predicted = outside.requires_grad_()

    assert grid_reprojection_loss(image, predicted, target).item() > 0.1

    image[:, 3] = 0
    loss = grid_reprojection_loss(image, predicted, target)
    loss.backward()

    assert loss.item() == 0
    torch.testing.assert_close(predicted.grad, torch.zeros_like(predicted))
    image[:, 3] = 1
    invalid_target = target + 2
    assert grid_reprojection_loss(image, predicted, invalid_target).item() == 0


def test_zero_weight_preserves_legacy_loss_and_gradients_exactly():
    image, target = fixture()
    shape = torch.zeros(1, 3, *GRID_HW)
    first = (target + 0.02).requires_grad_()
    second = first.detach().clone().requires_grad_()
    expected, metrics = compact_grid_loss((first, shape), target, shape)
    actual, actual_metrics = grid_training_loss(
        (second, shape), target, shape, image, weight=0
    )
    expected.backward()
    actual.backward()

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(second.grad, first.grad, rtol=0, atol=0)
    assert actual_metrics == metrics
    positive, positive_metrics = grid_training_loss(
        (second, shape), target, shape, image, weight=0.1
    )

    assert positive.item() > actual.item()
    assert positive_metrics["reprojection"] > 0


@pytest.mark.parametrize("weight", [-1, float("nan"), float("inf")])
def test_invalid_weight_is_rejected(weight):
    image, target = fixture()
    shape = torch.zeros(1, 3, *GRID_HW)

    with pytest.raises(ValueError, match="finite and nonnegative"):
        grid_training_loss((target, shape), target, shape, image, weight=weight)


def test_nonfinite_and_mismatched_inputs_fail_explicitly():
    image, target = fixture()

    with pytest.raises(ValueError, match="matching B2hw"):
        grid_reprojection_loss(image[:, :3], target, target)

    with pytest.raises(ValueError, match="dtype and device"):
        grid_reprojection_loss(image, target.double(), target.double())

    target[0, 0, 0, 0] = torch.nan

    with pytest.raises(ValueError, match="must be finite"):
        grid_reprojection_loss(image, target, target)


def checkpoint(path, model, **changes):
    metadata = {
        "training_sources": ["doc3d", "uvdoc-raw"],
        "manifest_sha256": "numerical-corpus-hash",
        "boundary_checkpoint_sha256": "numerical-boundary-hash",
        **changes,
    }
    torch.save(
        {
            "schema": SCHEMA,
            "config": model.config.to_dict(),
            "state_dict": model.state_dict(),
            "metadata": metadata,
        },
        path,
    )


def test_fine_tune_initialization_requires_matching_config_corpus_and_sources(tmp_path):
    original = CompactGridNet(CompactGridConfig(width=8))
    loaded = CompactGridNet(original.config)
    path = tmp_path / "grid.pt"
    checkpoint(path, original)
    digest = initialize_compact_training(
        loaded, path, "numerical-corpus-hash", "numerical-boundary-hash"
    )

    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()

    for first, second in zip(original.parameters(), loaded.parameters(), strict=True):
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    for corpus, boundary in (
        ("different-corpus", "numerical-boundary-hash"),
        ("numerical-corpus-hash", "different-boundary"),
    ):
        with pytest.raises(ValueError, match="architecture, corpus and boundary"):
            initialize_compact_training(loaded, path, corpus, boundary)

    with pytest.raises(ValueError, match="architecture, corpus and boundary"):
        initialize_compact_training(
            CompactGridNet(CompactGridConfig(width=16)),
            path,
            "numerical-corpus-hash",
            "numerical-boundary-hash",
        )

    checkpoint(path, original, training_sources=["unsupported"])

    with pytest.raises(ValueError, match="Doc3D/UVDoc-only"):
        initialize_compact_training(
            loaded, path, "numerical-corpus-hash", "numerical-boundary-hash"
        )


def test_reprojection_backward_is_deterministic_on_actual_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA runtime required")

    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        first_loss, first_grad = backward("cuda")
        second_loss, second_grad = backward("cuda")
        torch.testing.assert_close(second_loss, first_loss, rtol=0, atol=0)
        torch.testing.assert_close(second_grad, first_grad, rtol=0, atol=0)
    finally:
        torch.use_deterministic_algorithms(previous)

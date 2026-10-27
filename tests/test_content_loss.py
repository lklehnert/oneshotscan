"""Content supervision uses training references without adding inference inputs."""

import pytest
import torch

from oneshotscan.geometry.content_loss import content_alignment_loss
from oneshotscan.geometry.map_training import train_geometry


def content_fixture(device="cpu"):
    height, width = 32, 40
    y, x = torch.meshgrid(
        torch.linspace(0, 1, height, device=device),
        torch.linspace(0, 1, width, device=device),
        indexing="ij",
    )
    image = torch.stack((x, y, (x * 7).sin() * 0.25 + 0.5))[None]
    v, u = torch.meshgrid(
        torch.linspace(0.1, 0.9, 9, device=device),
        torch.linspace(0.1, 0.9, 7, device=device),
        indexing="ij",
    )
    target = torch.stack((u, v))[None]
    support = torch.ones(1, 1, height, width, device=device)
    return image, target, support


def test_identical_maps_have_zero_loss_and_detached_training_reference():
    image, target, support = content_fixture()
    image.requires_grad_()
    target.requires_grad_()
    support.requires_grad_()
    prediction = target.detach().clone().requires_grad_()
    loss, components = content_alignment_loss(
        image, prediction, target, support, output_size=32
    )
    assert loss.item() == pytest.approx(0, abs=1e-8)
    assert set(components) == {"content_intensity", "content_gradients"}
    loss.backward()

    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()
    assert image.grad is None
    assert target.grad is None
    assert support.grad is None


def test_source_content_misalignment_has_geometry_gradient():
    image, target, support = content_fixture()
    prediction = target.clone()
    prediction[:, 0] += 0.035
    prediction.requires_grad_()
    loss, components = content_alignment_loss(
        image, prediction, target, support, output_size=32
    )
    loss.backward()

    assert loss.item() > 0.01
    assert components["content_intensity"].item() > 0
    assert components["content_gradients"].item() > 0
    assert torch.isfinite(prediction.grad).all()
    assert prediction.grad[:, 0].sum() > 0


def test_moving_prediction_outside_page_cannot_hide_scored_content():
    image, target, support = content_fixture()
    support[..., :4, :] = 0
    support[..., -4:, :] = 0
    support[..., :, :4] = 0
    support[..., :, -4:] = 0
    prediction = target.clone()
    prediction[:, 0] += 1
    loss, _ = content_alignment_loss(image, prediction, target, support, output_size=32)

    assert loss.item() > 0.1


def test_reference_outside_image_is_excluded_even_with_clamped_support():
    image, target, support = content_fixture()
    prediction = target.clone().requires_grad_()
    target[:, 0] += 2
    loss, _ = content_alignment_loss(image, prediction, target, support, output_size=32)
    loss.backward()

    assert loss.item() == pytest.approx(0, abs=1e-8)
    assert torch.isfinite(prediction.grad).all()
    assert prediction.grad.abs().sum() == 0


def test_empty_reference_support_has_finite_zero_loss():
    image, target, support = content_fixture()
    prediction = (target + 0.03).requires_grad_()
    loss, _ = content_alignment_loss(
        image, prediction, target, support * 0, output_size=32
    )
    loss.backward()

    assert loss.item() == pytest.approx(0, abs=1e-8)
    assert torch.isfinite(prediction.grad).all()
    assert prediction.grad.abs().sum() == 0


def test_capture_weights_are_equal_despite_different_support_areas():
    image, target, support = content_fixture()
    images = image.repeat(2, 1, 1, 1)
    targets = target.repeat(2, 1, 1, 1)
    supports = support.repeat(2, 1, 1, 1)
    supports[1, :, :, :20] = 0
    predictions = targets.clone()
    predictions[0, 0] += 0.02
    predictions[1, 0] -= 0.04
    combined, _ = content_alignment_loss(
        images, predictions, targets, supports, output_size=32
    )
    separate = [
        content_alignment_loss(
            images[index : index + 1],
            predictions[index : index + 1],
            targets[index : index + 1],
            supports[index : index + 1],
            output_size=32,
        )[0]
        for index in range(2)
    ]

    assert combined.item() == pytest.approx(torch.stack(separate).mean().item())


@pytest.mark.parametrize("size", [0, 15, 17, 516, True, 32.0])
def test_invalid_sampling_budget_is_rejected(size):
    image, target, support = content_fixture()

    with pytest.raises(ValueError, match="multiple of four"):
        content_alignment_loss(image, target, target, support, output_size=size)


def test_invalid_support_shape_is_rejected():
    image, target, support = content_fixture()

    with pytest.raises(ValueError, match="paired XY"):
        content_alignment_loss(image, target, target, support[:, 0], output_size=32)


@pytest.mark.parametrize(
    "options",
    [
        {"content_weight": -1},
        {"content_weight": float("nan")},
        {"content_weight": float("inf")},
        {"content_weight": True},
        {"content_weight": 101},
        {"content_size": 31},
        {"content_size": True},
        {"content_weight": 1, "architecture": "unet-forward"},
    ],
)
def test_invalid_training_options_fail_before_gpu_or_output_access(
    tmp_path, monkeypatch, options
):
    def unexpected_gpu_probe():
        raise AssertionError("Validate options before probing CUDA")

    monkeypatch.setattr(torch.cuda, "is_available", unexpected_gpu_probe)
    output = tmp_path / "invalid-content-run"

    with pytest.raises(ValueError, match="Content"):
        train_geometry("unused", "unused", "unused", output, **options)

    assert not output.exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_content_gradient_is_deterministic():
    previous = torch.are_deterministic_algorithms_enabled()

    try:
        torch.use_deterministic_algorithms(True)
        image, target, support = content_fixture("cuda")
        results = []

        for _ in range(2):
            prediction = (target + 0.025).requires_grad_()
            loss, _ = content_alignment_loss(
                image, prediction, target, support, output_size=32
            )
            loss.backward()
            results.append((loss.detach().clone(), prediction.grad.clone()))

        assert torch.equal(results[0][0], results[1][0])
        assert torch.equal(results[0][1], results[1][1])
    finally:
        torch.use_deterministic_algorithms(previous)

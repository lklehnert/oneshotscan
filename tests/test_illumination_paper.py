from dataclasses import replace

import numpy as np
import pytest
import torch

from oneshotscan.lighting.illumination_paper import (
    PaperAwareShadowUNet,
    PaperShadowConfig,
    load_paper_checkpoint,
    paper_labels,
    save_paper_checkpoint,
    segmentation_loss,
    train_paper_model,
)


def config():
    return PaperShadowConfig(channels=4, detail_channels=4, refiner_channels=4)


class ConstantBackground(torch.nn.Module):
    def forward(self, image, prior, support):
        return torch.full_like(image, 0.4)


def test_paper_labels_protect_printed_color_and_dark_neutral_strokes():
    target = torch.full((1, 3, 8, 8), 0.97)
    target[:, :, 2, 2] = 0.3
    target[:, :, 3, 3] = torch.tensor([0.94, 0.97, 0.8])
    labels = paper_labels(target)

    assert labels.sum() == 62
    assert not labels[0, 2, 2] and not labels[0, 3, 3]
    assert labels[0, 0, 0]


def test_source_field_requires_paper_probability_and_reflectance_guards():
    model = PaperAwareShadowUNet(config()).eval()
    model.background = ConstantBackground()
    image = torch.full((1, 3, 48, 56), 0.3)
    image[:, :, 15, 15] = 0.04
    image[:, :, 20, 20] = torch.tensor([0.3, 0.24, 0.35])
    prior, support = torch.full_like(image, 0.4), torch.ones((1, 1, 48, 56))
    original = image.clone()

    with torch.no_grad():
        model.head.bias.fill_(20)
        field, logits, selected = model.predict_fields(image, prior, support)

    assert selected[0, 0, 0, 0]
    assert not selected[0, 0, 15, 15]
    assert not selected[0, 0, 20, 20]
    torch.testing.assert_close(field[:, :, 0, 0], image[:, :, 0, 0])
    torch.testing.assert_close(field[:, :, 15, 15], torch.full((1, 3), 0.4))
    torch.testing.assert_close(field[:, :, 20, 20], torch.full((1, 3), 0.4))
    torch.testing.assert_close(image, original)

    with torch.no_grad():
        model.head.bias.fill_(-20)
        field, _, selected = model.predict_fields(image, prior, support)

    assert not selected.any()
    torch.testing.assert_close(field, torch.full_like(image, 0.4))


def backward(device):
    torch.manual_seed(89)
    model = PaperAwareShadowUNet(config()).to(device).train()

    with torch.no_grad():
        model.decoder[-1][2].bias.fill_(0.5)

    image = torch.full((1, 3, 48, 56), 0.3, device=device)
    prior = torch.full_like(image, 0.4)
    support = torch.ones((1, 1, 48, 56), device=device)
    target = torch.full_like(image, 0.97)
    target[:, :, 15:20, 15:20] = 0.2
    valid = torch.ones((1, 48, 56), dtype=torch.bool, device=device)
    _, logits, _ = model.predict_fields(image, prior, support)
    loss = segmentation_loss(logits, target, valid)
    loss.backward()

    assert torch.isfinite(loss)
    assert model.head.weight.grad.abs().sum() > 0
    assert torch.isfinite(model.head.weight.grad).all()
    assert not model.background.training
    assert all(parameter.grad is None for parameter in model.background.parameters())


def test_segmentation_gradients_do_not_update_the_frozen_lighting_predictor():
    backward("cpu")


def test_segmentation_loss_masks_invalid_pixels_and_penalizes_print_errors():
    logits = torch.zeros((1, 1, 8, 8), requires_grad=True)
    target = torch.full((1, 3, 8, 8), 0.97)
    target[:, :, 4, 4] = 0.2
    valid = torch.ones((1, 8, 8), dtype=torch.bool)
    valid[:, 0] = False
    loss = segmentation_loss(logits, target, valid)
    loss.backward()

    assert logits.grad[0, 0, 0].abs().sum() == 0
    assert logits.grad[0, 0, 4, 4] == pytest.approx(-8 * logits.grad[0, 0, 3, 3].item())
    assert segmentation_loss(logits, target, torch.zeros_like(valid)) == 0

    with pytest.raises(ValueError, match="BHW masks"):
        segmentation_loss(logits, target, valid[:, None])

    invalid = target.clone()
    invalid[:, :, 0, 0] = torch.nan

    with pytest.raises(ValueError, match="BHW masks"):
        segmentation_loss(logits, invalid, valid)


def test_paper_checkpoint_round_trip_and_explicit_semantics(tmp_path):
    model = PaperAwareShadowUNet(config()).eval()
    path = tmp_path / "paper.pt"
    save_paper_checkpoint(path, model, {"purpose": "numerical contract only"})
    recovered, metadata = load_paper_checkpoint(path)
    image = torch.full((1, 3, 48, 56), 0.3)
    prior, support = torch.full_like(image, 0.4), torch.ones((1, 1, 48, 56))

    torch.testing.assert_close(
        recovered(image, prior, support), model(image, prior, support)
    )
    assert metadata["purpose"] == "numerical contract only"
    assert not path.with_suffix(".tmp").exists()
    assert (
        sum(parameter.numel() for parameter in PaperAwareShadowUNet().parameters())
        < 1_000_000
    )

    with pytest.raises(ValueError, match="encoded RGB"):
        replace(config(), correction_space="linear")

    with pytest.raises(ValueError, match="encoded RGB"):
        replace(config(), paper_threshold=float("nan"))

    with pytest.raises(ValueError, match="multiples of eight"):
        model(image[..., :-1], prior[..., :-1], support[..., :-1])

    torch.save({"schema": "different"}, path)

    with pytest.raises(ValueError, match="paper-aware"):
        load_paper_checkpoint(path)


def test_invalid_training_budget_precedes_files_and_cuda(tmp_path):
    output = tmp_path / "must-not-exist"

    with pytest.raises(ValueError, match="positive"):
        train_paper_model("absent", "absent", output, steps=0)

    assert not output.exists()


def test_actual_paper_cuda_backward_is_deterministic():
    if not torch.cuda.is_available():
        pytest.skip("CUDA runtime required")

    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        backward("cuda")
    finally:
        torch.use_deterministic_algorithms(previous)

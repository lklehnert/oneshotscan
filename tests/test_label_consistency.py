import json
import sys

import pytest
import torch

from oneshotscan.geometry.label_consistency import (
    label_cycle_losses,
    validate_label_weights,
)
from oneshotscan.geometry.map_training import mapping_loss, train_geometry


def unit_grid(height=13, width=9, *, device="cpu"):
    rows, columns = torch.meshgrid(
        torch.linspace(0, 1, height, device=device),
        torch.linspace(0, 1, width, device=device),
        indexing="ij",
    )
    return torch.stack((columns, rows))[None]


def identity_labels(*, device="cpu"):
    labels = unit_grid(97, 97, device=device)
    support = torch.ones_like(labels[:, :1], dtype=torch.bool)
    return labels, support


def training_batch():
    target = unit_grid()
    shape = torch.cat((target - 0.5, torch.zeros_like(target[:, :1])), dim=1)
    transform = torch.tensor([[[600.0, 0, 100], [0, 400, 50], [0, 0, 1]]])
    source = torch.einsum("bij,bjhw->bihw", transform[:, :2, :2], target)
    source = source + transform[:, :2, 2, None, None]
    labels, support = identity_labels()
    batch = {
        "canonical_xy": source.permute(0, 2, 3, 1),
        "canonical_xyz": shape.permute(0, 2, 3, 1),
        "unit_to_photo": transform,
        "photo_hw": torch.tensor([[640, 960]]),
        "material_uv": labels,
        "label_support": support,
    }
    return batch, target, shape


def test_exact_identity_cycle_and_lines_are_zero_with_finite_gradients():
    labels, support = identity_labels()
    target = unit_grid()
    prediction = target.clone().requires_grad_()
    parts = label_cycle_losses(prediction, target, labels, support)
    loss = sum(parts[name] for name in parts if name.endswith("paper320"))
    loss.backward()
    assert loss < 1e-4
    assert parts["label_eligible_fraction"] == 1
    assert parts["label_supported_fraction"] == 1
    assert torch.isfinite(prediction.grad).all()


def test_straightness_leaves_translation_ambiguity_but_cycle_anchors_it():
    labels, support = identity_labels()
    target = unit_grid()
    prediction = (target + 0.02).requires_grad_()
    parts = label_cycle_losses(prediction, target, labels, support)
    assert parts["label_line_paper320"] < 1e-4
    assert parts["label_cycle_paper320"] > 5
    assert parts["label_escape_paper320"] > 0
    parts["label_cycle_paper320"].backward()
    assert prediction.grad.abs().sum() > 0


def test_cross_line_shear_is_penalized():
    labels, support = identity_labels()
    target = unit_grid()
    prediction = target.clone()
    prediction[:, 0] += 0.05 * target[:, 1]
    parts = label_cycle_losses(prediction, target, labels, support)
    assert parts["label_line_paper320"] > 0.5
    assert parts["label_cycle_paper320"] > 1


def test_sharp_corner_in_photo_space_can_be_exactly_straight_in_paper_space():
    photo = unit_grid(97, 97)
    labels = torch.cat(
        (
            (photo[:, :1] - 0.1) / 0.8,
            (photo[:, 1:] - 0.1 - 0.06 * ((photo[:, :1] - 0.1) / 0.8 - 0.5).abs())
            / 0.8,
        ),
        dim=1,
    )
    support = ((labels >= 0) & (labels <= 1)).all(1, keepdim=True)
    labels = torch.where(support, labels, 0)
    material = unit_grid()
    target = torch.cat(
        (
            0.1 + 0.8 * material[:, :1],
            0.1 + 0.8 * material[:, 1:] + 0.06 * (material[:, :1] - 0.5).abs(),
        ),
        dim=1,
    )
    exact = label_cycle_losses(target, target, labels, support)
    assert exact["label_cycle_paper320"] < 1e-4
    assert exact["label_line_paper320"] < 1e-4

    uncorrected = target.clone()
    uncorrected[:, 1] -= 0.06 * (material[:, 0] - 0.5).abs()
    wrong = label_cycle_losses(uncorrected, target, labels, support)
    assert wrong["label_line_paper320"] > 0.5
    assert wrong["label_cycle_paper320"] > 1


def test_rotated_foreground_uses_canonical_material_axes():
    photo = unit_grid(97, 97)
    labels = torch.stack((photo[:, 1], 1 - photo[:, 0]), dim=1)
    support = torch.ones_like(labels[:, :1], dtype=torch.bool)
    material = unit_grid()
    target = torch.stack((1 - material[:, 1], material[:, 0]), dim=1)
    parts = label_cycle_losses(target, target, labels, support)
    assert parts["label_cycle_paper320"] < 1e-4
    assert parts["label_line_paper320"] < 1e-4
    assert parts["label_supported_fraction"] == 1


def test_annotation_holes_and_nan_padding_are_excluded_without_nan_gradients():
    labels, support = identity_labels()
    support[..., 35:62, 35:62] = False
    labels = torch.where(support, labels, float("nan"))
    target = unit_grid()
    prediction = (target + 0.01).requires_grad_()
    parts = label_cycle_losses(prediction, target, labels, support)
    loss = sum(parts[name] for name in parts if name.endswith("paper320"))
    loss.backward()
    assert 0 < parts["label_eligible_fraction"] < 1
    assert torch.isfinite(loss)
    assert torch.isfinite(prediction.grad).all()


def test_leaving_label_support_incurs_escape_penalty_even_with_no_valid_cycles():
    labels, support = identity_labels()
    support[..., 35:62, 35:62] = False
    labels = torch.where(support, labels, 0)
    target = unit_grid()
    prediction = torch.full_like(target, 0.5, requires_grad=True)
    parts = label_cycle_losses(prediction, target, labels, support)
    assert parts["label_supported_fraction"] == 0
    assert parts["label_cycle_paper320"] == 0
    assert parts["label_line_paper320"] == 0
    assert parts["label_escape_paper320"].detach().item() == pytest.approx(320)


def test_outside_coordinates_are_safe_and_receive_a_differentiable_penalty():
    labels, support = identity_labels()
    target = unit_grid()
    prediction = torch.full_like(target, 1.3, requires_grad=True)
    parts = label_cycle_losses(prediction, target, labels, support)
    parts["label_escape_paper320"].backward()
    assert parts["label_supported_fraction"] == 0
    assert parts["label_escape_paper320"] > 100
    assert torch.isfinite(prediction.grad).all()
    assert (prediction.grad > 0).all()


def test_empty_label_support_has_zero_auxiliary_loss():
    labels, support = identity_labels()
    target = unit_grid()
    support.zero_()
    prediction = (target + 0.02).requires_grad_()
    parts = label_cycle_losses(prediction, target, labels, support)
    loss = sum(parts[name] for name in parts if name.endswith("paper320"))
    loss.backward()
    assert loss == 0
    assert parts["label_eligible_fraction"] == 0
    assert torch.isfinite(prediction.grad).all()


def test_labels_and_target_coordinates_do_not_receive_training_gradients():
    labels, support = identity_labels()
    labels.requires_grad_()
    target = unit_grid().requires_grad_()
    prediction = (target.detach() + 0.01).requires_grad_()
    parts = label_cycle_losses(prediction, target, labels, support)
    parts["label_cycle_paper320"].backward()
    assert labels.grad is None
    assert target.grad is None
    assert prediction.grad.abs().sum() > 0


def test_batch_has_independent_support_and_shape():
    labels, support = identity_labels()
    target = unit_grid()
    prediction = torch.cat((target, target + 0.02))
    parts = label_cycle_losses(
        prediction,
        target.expand(2, -1, -1, -1),
        labels.expand(2, -1, -1, -1),
        support.expand(2, -1, -1, -1),
    )
    assert 0 < parts["label_cycle_paper320"] < 6.4
    assert parts["label_eligible_fraction"] == 1


def test_mapping_loss_defaults_do_not_require_dense_forward_labels():
    batch, target, shape = training_batch()
    del batch["material_uv"], batch["label_support"]
    prediction = torch.cat((target, shape), dim=1)
    _, parts = mapping_loss([prediction], batch)
    assert set(parts) == {
        "position_320eq",
        "tail_320eq",
        "increments_320eq",
        "relative_shape",
    }


def test_weighted_mapping_loss_has_label_diagnostics_and_finite_gradients():
    batch, target, shape = training_batch()
    prediction = torch.cat((target + 0.02, shape), dim=1).requires_grad_()
    base, _ = mapping_loss([prediction], batch)
    enhanced, parts = mapping_loss(
        [prediction], batch, line_weight=0.5, cycle_weight=0.5
    )
    enhanced.backward()
    assert enhanced > base
    assert parts["label_cycle_paper320"] > 5
    assert parts["label_escape_paper320"] > 0
    assert torch.isfinite(prediction.grad).all()


def test_unavailable_forward_labels_cannot_remove_all_node_coordinate_penalties():
    batch, target, shape = training_batch()
    batch["label_support"].zero_()
    exact = torch.cat((target, shape), dim=1)
    shifted = torch.cat((target + 0.02, shape), dim=1)
    minimum, _ = mapping_loss([exact], batch, line_weight=1, cycle_weight=1)
    loss, parts = mapping_loss([shifted], batch, line_weight=1, cycle_weight=1)
    assert loss > minimum + 1
    assert parts["label_eligible_fraction"] == 0
    assert parts["position_320eq"] > 1


@pytest.mark.parametrize("invalid", [-1, 101, float("nan"), float("inf"), True, "1"])
@pytest.mark.parametrize("which", ["line", "cycle"])
def test_invalid_weights_are_rejected_before_training_io(invalid, which):
    values = {"line_weight": 0, "cycle_weight": 0}
    values[f"{which}_weight"] = invalid
    with pytest.raises(ValueError, match="Label consistency"):
        validate_label_weights(**values)

    with pytest.raises(ValueError, match="Label consistency"):
        train_geometry("missing", "missing", "missing", "missing", **values)


def test_forward_only_model_does_not_silently_ignore_consistency():
    with pytest.raises(ValueError, match="requires a backward map"):
        train_geometry(
            "missing",
            "missing",
            "missing",
            "missing",
            architecture="unet-forward",
            line_weight=0.5,
        )


def test_cli_passes_both_consistency_weights(monkeypatch, capsys):
    import oneshotscan.geometry.map_training as training

    received = {}

    def fake_train(**arguments):
        received.update(arguments)
        return {"test": True}

    monkeypatch.setattr(training, "train_geometry", fake_train)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_geometry",
            "--manifest",
            "manifest",
            "--boundary",
            "boundary",
            "--native-rgb-root",
            "native",
            "--output",
            "output",
            "--line-weight",
            "0.5",
            "--cycle-weight",
            "0.25",
        ],
    )
    training.main()
    assert received["line_weight"] == 0.5
    assert received["cycle_weight"] == 0.25
    assert json.loads(capsys.readouterr().out) == {"test": True}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_real_cuda_label_composition_has_deterministic_finite_gradients():
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        labels, support = identity_labels(device="cuda")
        target = unit_grid(device="cuda")
        prediction = (target + 0.01).requires_grad_()
        parts = label_cycle_losses(prediction, target, labels, support)
        loss = sum(parts[name] for name in parts if name.endswith("paper320"))
        loss.backward()
        assert torch.isfinite(loss)
        assert torch.isfinite(prediction.grad).all()
        assert prediction.grad.abs().sum() > 0
    finally:
        torch.use_deterministic_algorithms(previous)

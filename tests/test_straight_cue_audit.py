import math

import numpy as np
import pytest
import torch

from oneshotscan.evaluation.straight_cue_audit import (
    METHODS,
    ideal_cue_fields,
    native_field_errors,
)


def test_source_errors_use_full_native_affine_without_320_rescaling():
    target = torch.full((1, 2, 3, 4), 0.5, dtype=torch.float64)
    field = torch.zeros(1, 5, 3, 4, dtype=torch.float64)
    field[:, :2] = target + target.new_tensor([0.01, 0.02])[None, :, None, None]
    transform = target.new_tensor([[[1200, 30, 100], [20, 800, 150], [0, 0, 1]]])
    errors = native_field_errors(field, target, transform)
    expected = math.hypot(12.6, 16.2)
    np.testing.assert_allclose(errors, expected, rtol=1e-12)
    assert errors.shape == (12,)


def test_source_scoring_retains_each_target_node():
    target = torch.zeros(1, 2, 2, 2)
    field = torch.zeros(1, 5, 2, 2)
    field[0, 0, 0, 1] = 0.25
    transform = torch.diag(torch.tensor([100.0, 200.0, 1.0]))[None]
    errors = native_field_errors(field, target, transform)
    np.testing.assert_allclose(np.sort(errors), [0, 0, 0, 25])


def test_field_scoring_resizes_the_field_to_the_fixed_scoring_grid():
    field = torch.zeros(1, 5, 2, 2)
    field[:, 0] = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    target = torch.zeros(1, 2, 3, 5)
    target[:, 0] = torch.linspace(0, 1, 5)
    errors = native_field_errors(field, target, torch.eye(3)[None])
    np.testing.assert_allclose(errors, 0, atol=1e-7)


@pytest.mark.parametrize("failure", ["nonfinite", "projective", "batch"])
def test_source_scoring_rejects_invalid_frames(failure):
    target = torch.zeros(1, 2, 2, 2)
    field = torch.zeros(1, 5, 2, 2)
    transform = torch.eye(3)[None]

    if failure == "nonfinite":
        field[0, 0, 0, 0] = float("nan")
    elif failure == "projective":
        transform[0, 2, 0] = 0.1
    else:
        target = target.expand(2, -1, -1, -1)

    with pytest.raises(ValueError):
        native_field_errors(field, target, transform)


class DiagnosticModel:
    def __init__(self, *, fail_fit=False):
        self.fail_fit = fail_fit
        self.received_direction = None
        self.received_confidence = None
        self.coarse_calls = 0

    def coarse_condition(self, image, mask):
        self.coarse_calls += 1
        condition = torch.zeros(1, 13, 3, 4)
        field = torch.full((1, 5, 3, 4), 0.25)
        return condition, field

    def line_supervision(self, batch, condition):
        direction = torch.ones(1, 1, 3, 4)
        confidence = torch.full_like(direction, 0.75)
        valid = torch.ones_like(direction)
        valid[0, 0, 1, 1] = 0
        return direction, confidence, valid

    def field_from_lines(self, direction, confidence, coarse):
        self.received_direction = direction
        self.received_confidence = confidence
        return coarse + 0.1

    def field_from_structure(self, direction, confidence, condition, coarse):
        if self.fail_fit:
            raise ValueError("Intentional diagnostic solver rejection")

        self.received_direction = direction
        self.received_confidence = confidence
        return coarse + 0.2


def test_ideal_cues_only_change_diagnostic_correction_and_mask_invalid_cues():
    horizontal = DiagnosticModel()
    unoriented = DiagnosticModel()
    batch = {
        "image": torch.zeros(1, 3, 16, 16),
        "mask": torch.ones(1, 1, 16, 16),
    }
    fields, diagnostics = ideal_cue_fields(horizontal, unoriented, batch)
    assert set(fields) == set(METHODS)
    assert horizontal.coarse_calls == 1
    assert unoriented.coarse_calls == 0
    torch.testing.assert_close(fields["learned_coarse"], torch.full((1, 5, 3, 4), 0.25))
    assert horizontal.received_direction[0, 0, 1, 1] == 0
    assert horizontal.received_confidence[0, 0, 1, 1] == 0
    assert unoriented.received_confidence[0, 0, 1, 1] == 0
    assert diagnostics["ideal_horizontal_cues"]["valid_fraction"] == pytest.approx(
        11 / 12
    )


def test_a_rejected_direction_fit_retains_the_other_diagnostic_methods():
    horizontal = DiagnosticModel()
    unoriented = DiagnosticModel(fail_fit=True)
    batch = {
        "image": torch.zeros(1, 3, 16, 16),
        "mask": torch.ones(1, 1, 16, 16),
    }
    fields, diagnostics = ideal_cue_fields(horizontal, unoriented, batch)
    assert set(fields) == {"learned_coarse", "ideal_horizontal_cues"}
    assert diagnostics["ideal_unoriented_cues"]["rejected"]
    assert (
        "Intentional diagnostic solver rejection"
        in diagnostics["ideal_unoriented_cues"]["reason"]
    )


def test_diagnostic_loads_actual_checkpoint_interfaces(tmp_path):
    from oneshotscan.boundary.model import BoundaryNet, SCHEMA
    from oneshotscan.evaluation.straight_cue_audit import load_diagnostic_models
    from oneshotscan.geometry.dense_map import (
        DenseBackwardUNet,
        DenseMapConfig,
        save_dense_checkpoint,
    )

    coarse = DenseBackwardUNet(
        DenseMapConfig(
            input_size=128,
            grid_rows=9,
            grid_cols=7,
            base_channels=16,
        )
    )
    boundary = BoundaryNet()
    coarse_path = tmp_path / "coarse.pt"
    boundary_path = tmp_path / "boundary.pt"
    save_dense_checkpoint(coarse_path, coarse, {})
    torch.save(
        {
            "schema": SCHEMA,
            "state_dict": boundary.state_dict(),
            "metadata": {},
        },
        boundary_path,
    )

    horizontal, unoriented, loaded_boundary = load_diagnostic_models(
        coarse_path, boundary_path, device="cpu"
    )
    assert horizontal.coarse is unoriented.coarse
    assert not horizontal.training
    assert not unoriented.training
    assert not loaded_boundary.training
    assert all(
        not parameter.requires_grad for parameter in horizontal.coarse.parameters()
    )

    for key, expected in coarse.state_dict().items():
        torch.testing.assert_close(horizontal.coarse.state_dict()[key], expected)

    for key, expected in boundary.state_dict().items():
        torch.testing.assert_close(loaded_boundary.state_dict()[key], expected)

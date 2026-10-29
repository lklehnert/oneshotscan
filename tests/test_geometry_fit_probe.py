"""Training-only capture selection and composition-frame coordinate metrics."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from oneshotscan.evaluation.fit_probe import (
    balanced_training_indices,
    error_statistics,
    source_coordinate_errors,
    train_fixed_captures,
)


def training_entries():
    return [
        {"id": f"{source}-{index}", "source_dataset": source, "split": "train"}
        for source in ("doc3d", "uvdoc-raw")
        for index in range(7)
    ]


def test_probe_selection_is_balanced_unique_and_reproducible():
    entries = training_entries()
    selected = balanced_training_indices(entries)

    assert selected == balanced_training_indices(entries)
    assert len(selected) == len(set(selected)) == 8
    assert sum(entries[index]["source_dataset"] == "doc3d" for index in selected) == 4
    assert (
        sum(entries[index]["source_dataset"] == "uvdoc-raw" for index in selected) == 4
    )

    shuffled = list(reversed(entries))
    reordered = balanced_training_indices(shuffled)
    assert [entries[index]["id"] for index in selected] == [
        shuffled[index]["id"] for index in reordered
    ]


def test_probe_rejects_validation_capture_selection():
    entries = training_entries()
    entries[-1]["split"] = "validation"

    with pytest.raises(ValueError, match="validation"):
        balanced_training_indices(entries)


@pytest.mark.parametrize("per_source", [0, -1, True, 1.5])
def test_probe_requires_a_positive_capture_count(per_source):
    with pytest.raises(ValueError, match="positive"):
        balanced_training_indices(training_entries(), per_source=per_source)


def test_probe_requires_both_training_sources():
    entries = training_entries()[:7]

    with pytest.raises(ValueError, match="both Doc3D and UVDoc"):
        balanced_training_indices(entries)


def test_source_errors_use_full_anisotropic_source_transform():
    target = torch.zeros((1, 2, 2, 3))
    prediction = target.clone()
    prediction[:, 0] = 0.03
    prediction[:, 1] = 0.04
    transform = torch.tensor([[[100.0, 0, 19], [0, 200.0, 31], [0, 0, 1]]])
    errors = source_coordinate_errors(prediction, target, transform)

    assert errors.shape == (1, 2, 3)
    assert torch.allclose(errors, torch.full_like(errors, np.sqrt(73)), atol=1e-5)


def test_source_errors_support_projective_division_and_gradients():
    target = torch.zeros((1, 2, 2, 2))
    prediction = torch.full_like(target, 0.5, requires_grad=True)
    transform = torch.tensor([[[100.0, 0, 0], [0, 200.0, 0], [1, 0, 1]]])
    errors = source_coordinate_errors(prediction, target, transform)
    errors.mean().backward()

    assert torch.allclose(errors, torch.full_like(errors, np.sqrt(12500) / 1.5))
    assert torch.isfinite(prediction.grad).all()
    assert prediction.grad.abs().sum() > 0


def test_source_errors_reject_transform_poles_and_shape_mismatches():
    field = torch.zeros((1, 2, 2, 2))
    transform = torch.eye(3)[None]
    transform[:, 2] = 0

    with pytest.raises(ValueError, match="invalid source transform"):
        source_coordinate_errors(field, field, transform)

    with pytest.raises(ValueError, match="matching"):
        source_coordinate_errors(field, field[:, :1], torch.eye(3)[None])


def test_statistics_include_all_points_and_reject_missing_values():
    statistics = error_statistics(torch.tensor([0.0, 1.0, 2.0, 1000.0]))

    assert statistics["median"] == 1.5
    assert statistics["p95"] > 800
    assert statistics["maximum"] == 1000

    with pytest.raises(ValueError, match="finite errors"):
        error_statistics(torch.tensor([0.0, float("nan")]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
@pytest.mark.parametrize("objective", ["standard", "coordinates"])
def test_probe_optimizer_uses_actual_coordinate_target_contract(tmp_path, objective):
    vertical, horizontal = torch.meshgrid(
        torch.linspace(0, 1, 5), torch.linspace(0, 1, 7), indexing="ij"
    )
    unit = torch.stack((horizontal, vertical))
    surface = torch.cat((unit, torch.zeros_like(unit[:1])))

    class TinyCoordinateModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(grid_hw=(5, 7))
            self.field = torch.nn.Parameter(torch.cat((unit + 0.02, surface))[None])

        def training_predictions(self, image, mask):
            return [self.field.expand(len(image), -1, -1, -1)]

        def forward(self, image, mask):
            prediction = self.training_predictions(image, mask)[-1]
            return prediction[:, :2], prediction[:, 2:]

    batch = {
        "image": torch.ones(4, 3, 16, 16),
        "mask": torch.ones(4, 1, 16, 16),
        "canonical_xy": (unit * 100).permute(1, 2, 0)[None].repeat(4, 1, 1, 1),
        "canonical_xyz": surface.permute(1, 2, 0)[None].repeat(4, 1, 1, 1),
        "unit_to_photo": torch.diag(torch.tensor([100.0, 100.0, 1.0]))[None].repeat(
            4, 1, 1
        ),
        "photo_hw": torch.full((4, 2), 100),
    }
    model = TinyCoordinateModel()
    initial = model.field.detach().clone()
    result = train_fixed_captures(
        model, batch, objective=objective, steps=2, output=tmp_path
    )

    assert result["steps"] == 2
    assert np.isfinite(result["final"]["p95"])
    assert not torch.equal(model.field.detach().cpu(), initial)
    assert torch.isfinite(model.field.grad).all()

    with np.load(tmp_path / f"{objective}-final.npz") as saved:
        assert saved["predicted_unit_xy"].shape == (4, 2, 5, 7)
        assert saved["source_errors"].shape == (4, 5, 7)

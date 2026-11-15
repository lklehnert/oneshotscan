from pathlib import Path

import numpy as np
import pytest
import torch

from research.raw_v3_learning.data import reflect_batch
from research.raw_v3_learning.fine_tune import (
    evaluate,
    fixed_chart_errors,
    geometry_loss,
    trainable_parameters,
)


def test_source_and_material_reflections_are_consistent_and_involutive():
    images = torch.arange(2 * 3 * 5 * 7).reshape(2, 3, 5, 7).float()
    grid = torch.randn(2, 2, 5, 7)
    horizontal = torch.tensor([True, False])
    vertical = torch.tensor([False, True])
    rgb, xy = reflect_batch(images, grid, horizontal, vertical)
    assert torch.equal(rgb[0], images[0].flip(-1))
    assert torch.equal(xy[0, 0], -grid[0, 0].flip(-1))
    assert torch.equal(xy[0, 1], grid[0, 1].flip(-1))
    assert torch.equal(xy[1, 1], -grid[1, 1].flip(-2))
    restored_rgb, restored_xy = reflect_batch(rgb, xy, horizontal, vertical)
    assert torch.equal(restored_rgb, images)
    assert torch.equal(restored_xy, grid)


def test_loss_zero_at_target_and_finite_gradient():
    target = torch.randn(2, 2, 5, 7)
    assert geometry_loss(target, target).item() == 0
    prediction = (target + 0.01).requires_grad_()
    loss = geometry_loss(prediction, target)
    loss.backward()
    assert loss.item() > 0
    assert torch.isfinite(prediction.grad).all()


def test_trainable_scope_and_frozen_batchnorm_statistics():
    model = torch.nn.Module()
    model.encoder = torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 1), torch.nn.BatchNorm2d(4)
    )
    model.out_point_positions2D = torch.nn.Conv2d(4, 2, 1)
    model.out_point_positions3D = torch.nn.Conv2d(4, 3, 1)
    trainable_parameters(model, "head")
    assert not model.encoder[0].weight.requires_grad
    assert model.out_point_positions2D.weight.requires_grad
    assert not model.out_point_positions3D.weight.requires_grad
    assert not model.encoder[1].training
    trainable_parameters(model, "full")
    assert model.encoder[0].weight.requires_grad
    assert not model.out_point_positions3D.weight.requires_grad
    assert not model.encoder[1].training


def test_scoring_never_rotates_predictions_to_fit_a_target():
    x, y = np.meshgrid(np.linspace(50, 400, 31), np.linspace(60, 650, 45))
    target = np.stack([x, y], axis=-1)
    zero, failure = fixed_chart_errors(target.copy(), target)
    assert failure is None and not zero.any()
    wrong_chart, failure = fixed_chart_errors(target[::-1, ::-1].copy(), target)
    assert failure is None and np.median(wrong_chart) > 100
    folded, failure = fixed_chart_errors(target[:, ::-1].copy(), target)
    assert failure is not None
    assert np.all(folded == np.hypot(712, 488))


def test_all_predictions_are_persisted_before_development_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    x, y = torch.meshgrid(
        torch.linspace(-0.7, 0.7, 45), torch.linspace(-0.7, 0.7, 31), indexing="ij"
    )
    grid = torch.stack([y, x])

    class Model:
        def __call__(self, image):
            return grid[None], None

    class Corpus:
        development = [{"id": "00000"}, {"id": "00001"}]

        def rgb(self, record):
            assert not (tmp_path / "labels-opened").exists()
            return torch.zeros(3, 4, 4)

        def target(self, record):
            with np.load(
                tmp_path / "development-00000/predictions.npz", allow_pickle=False
            ) as saved:
                assert len(saved["ids"]) == len(self.development)
            (tmp_path / "labels-opened").touch()
            return grid

    result = evaluate(Model(), Corpus(), tmp_path, 0)
    assert result["median_px"] == 0
    assert result["rejected"] == 0

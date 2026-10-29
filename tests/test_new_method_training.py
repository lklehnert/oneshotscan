"""Target and checkpoint tests with synthetic fixtures and a scalar dummy model."""

import numpy as np
import pytest
import torch
from torch import nn

from oneshotscan.geometry import new_method_training
from oneshotscan.geometry.new_method_data import geometry_training_batch


class FixturePages:
    split = "train"

    def __init__(self, *arguments, seed=0):
        self.rng = np.random.default_rng(seed)
        self.entries = [
            {"id": "fixture-doc3d", "source_dataset": "doc3d"},
            {"id": "fixture-uvdoc", "source_dataset": "uvdoc-raw"},
        ]
        v, u = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 7), indexing="ij")
        self.xy = np.stack((12 + 40 * u, 8 + 48 * v), axis=-1).astype(np.float32)
        xyz = np.stack((u, v * 1.2, np.ones_like(u)), axis=-1).astype(np.float32)
        self.samples = [{"xyz": xyz.copy()}, {"xyz": xyz.copy()}]
        self.turns = 0

    def __len__(self):
        return 2

    def composition(self, index):
        image = np.full((64, 64, 3), 0.9, dtype=np.float32)
        image[12:55:7, 15:50] = 0.1
        image[10:56, 20:45:9] = 0.35
        image *= float(self.rng.uniform(0.85, 1))
        xy = self.xy.copy()

        for _ in range(self.turns):
            xy = np.stack((xy[..., 1], 63 - xy[..., 0]), axis=-1)

        return np.rot90(image, self.turns).copy(), np.ones((64, 64)), xy


class ScalarFixtureModel(nn.Module):
    """Exercise the trainer without training a document model on test fixtures."""

    def __init__(self):
        super().__init__()
        self.parameter = nn.Parameter(torch.tensor(0.1))
        self.config = {"scalar_unit_test_fixture": True}

    def forward(self, photo, xy=None, aspect=None, time=None):
        if xy is None:
            return photo.square().mean(dim=(-3, -2, -1)) * self.parameter

        return (
            torch.ones_like(xy) * self.parameter,
            torch.ones_like(aspect) * self.parameter,
        )


def test_training_targets_preserve_source_centers_through_resizing():
    pages = FixturePages(seed=113)
    batch = geometry_training_batch(pages, [0, 1], input_size=32, grid_hw=(9, 7))
    assert batch.photo.shape == (2, 3, 32, 32)
    expected = (torch.from_numpy(pages.xy) + 0.5) * (2 / 64) - 1
    torch.testing.assert_close(batch.xy[0].permute(1, 2, 0), expected)
    torch.testing.assert_close(
        batch.log_aspect, torch.full((2,), float(np.log(1 / 1.2)))
    )
    assert batch.identifiers == ("fixture-doc3d", "fixture-uvdoc")


def test_material_origin_and_aspect_rotate_together():
    pages = FixturePages(seed=113)
    pages.turns = 1
    batch = geometry_training_batch(pages, [0], input_size=64, grid_hw=(9, 7))
    expected_corner = (torch.tensor([8.0, 11.0]) + 0.5) * (2 / 64) - 1
    torch.testing.assert_close(batch.xy[0, :, 0, 0], expected_corner)
    assert batch.log_aspect.item() == pytest.approx(np.log(1.2), abs=1e-6)


def test_target_builder_rejects_development_split():
    pages = FixturePages()
    pages.split = "validation"

    with pytest.raises(ValueError, match="training split"):
        geometry_training_batch(pages, [0])


@pytest.mark.parametrize("method", new_method_training.METHODS)
def test_trainer_writes_complete_final_step_and_blocks_replay(
    tmp_path, monkeypatch, method
):
    monkeypatch.setattr(new_method_training, "CaptureRGBPages", FixturePages)
    monkeypatch.setattr(new_method_training, "_model", lambda _: ScalarFixtureModel())
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}\n")
    output = tmp_path / "trial"
    arguments = {
        "method": method,
        "steps": 2,
        "batch_size": 2,
        "input_size": 64,
        "device": "cpu",
        "patch_count": 2,
    }
    report = new_method_training.train_new_method(
        manifest, tmp_path, output, **arguments
    )
    assert report["optimizer_steps"] == 2
    assert report["unique_training_ids"] == ["fixture-doc3d", "fixture-uvdoc"]
    assert report["metadata"]["checkpoint_selection"].startswith("predeclared final")
    assert report["metadata"]["all_parameters_trainable"] is True
    final = torch.load(output / "final.pt", weights_only=True)
    latest = torch.load(output / "latest.pt", weights_only=True)
    assert final["step"] == latest["step"] == 2
    assert final["identity"] == latest["identity"] == report["identity"]
    torch.testing.assert_close(
        final["model"]["parameter"], latest["model"]["parameter"]
    )

    with pytest.raises(FileExistsError, match="already completed"):
        new_method_training.train_new_method(
            manifest, tmp_path, output, resume=True, **arguments
        )


def test_interrupted_recovery_restores_training_rng_and_optimizer(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(new_method_training, "CaptureRGBPages", FixturePages)
    monkeypatch.setattr(new_method_training, "_model", lambda _: ScalarFixtureModel())
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}\n")
    arguments = {
        "method": "geometry-flow",
        "steps": 3,
        "batch_size": 2,
        "input_size": 64,
        "device": "cpu",
    }
    clean = new_method_training.train_new_method(
        manifest, tmp_path, tmp_path / "clean", **arguments
    )
    original_loss = new_method_training.flow_training_loss
    calls = 0

    def interrupted(*values):
        nonlocal calls
        calls += 1

        if calls == 2:
            raise RuntimeError("intentional interrupted-training fixture")

        return original_loss(*values)

    monkeypatch.setattr(new_method_training, "flow_training_loss", interrupted)
    output = tmp_path / "interrupted"

    with pytest.raises(RuntimeError, match="intentional interrupted"):
        new_method_training.train_new_method(manifest, tmp_path, output, **arguments)

    assert (output / "progress.json").is_file()
    assert not (output / "summary.json").is_file()
    monkeypatch.setattr(new_method_training, "flow_training_loss", original_loss)
    resumed = new_method_training.train_new_method(
        manifest, tmp_path, output, resume=True, **arguments
    )
    clean_weights = torch.load(tmp_path / "clean/final.pt", weights_only=True)["model"]
    resumed_weights = torch.load(output / "final.pt", weights_only=True)["model"]
    assert clean["identity"] == resumed["identity"]

    for name in clean_weights:
        torch.testing.assert_close(
            clean_weights[name], resumed_weights[name], rtol=0, atol=0
        )

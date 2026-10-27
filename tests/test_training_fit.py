"""Controls for train-only selection and exact prepared-photo residuals."""

import json

import numpy as np
import pytest
import torch

from oneshotscan.data.rgb_data import SCHEMA
from oneshotscan.evaluation.training_fit import (
    objective_loss,
    select_training_cases,
    source_pixel_delta,
)


def manifest_fixture(tmp_path):
    payload = {
        "schema": SCHEMA,
        "input_hw": [640, 640],
        "training_sources": ["doc3d", "uvdoc-raw"],
        "samples": [
            {
                "id": f"{source}-{split}-{index}",
                "source_dataset": source,
                "geometry_id": f"{source}-{split}-{index}",
                "split": split,
            }
            for source in ("doc3d", "uvdoc-raw")
            for split in ("train", "validation")
            for index in range(4)
        ],
        "textures": [
            {"family": "train", "split": "train"},
            {"family": "held-out", "split": "validation"},
        ],
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(payload))
    return manifest


def test_subset_never_includes_validation_and_preserves_original(tmp_path):
    manifest = manifest_fixture(tmp_path)
    original = manifest.read_bytes()
    subset = select_training_cases(
        manifest, tmp_path / "subset.json", cases_per_source=2, seed=809
    )
    assert len(subset["samples"]) == 4
    assert all(entry["split"] == "train" for entry in subset["samples"])
    assert all(entry["split"] == "train" for entry in subset["textures"])
    assert manifest.read_bytes() == original
    repeated = select_training_cases(
        manifest, tmp_path / "subset-2.json", cases_per_source=2, seed=809
    )
    assert repeated == subset

    with pytest.raises(FileExistsError):
        select_training_cases(
            manifest, tmp_path / "subset.json", cases_per_source=2, seed=809
        )


@pytest.mark.parametrize("count", [0, -1, True, 1.5, 5])
def test_invalid_case_counts_fail_before_writing(tmp_path, count):
    manifest = manifest_fixture(tmp_path)
    subset = tmp_path / "subset.json"

    with pytest.raises(ValueError):
        select_training_cases(manifest, subset, cases_per_source=count, seed=809)

    assert not subset.exists()


def test_subset_root_cannot_change_relative_dataset_paths(tmp_path):
    manifest = manifest_fixture(tmp_path)

    with pytest.raises(ValueError, match="root"):
        select_training_cases(
            manifest, tmp_path / "nested/subset.json", cases_per_source=1, seed=809
        )


def test_pixel_residual_uses_photo_matrix_and_retains_gradients():
    target = torch.zeros(1, 2, 2, 2)
    prediction = torch.zeros(1, 5, 2, 2)
    prediction[:, 0] = 0.01
    prediction[:, 1] = 0.02
    prediction.requires_grad_()
    batch = {
        "canonical_xy": target.permute(0, 2, 3, 1),
        "canonical_xyz": torch.zeros(1, 2, 2, 3),
        "photo_hw": torch.tensor([[400, 600]]),
        "unit_to_photo": torch.tensor(
            [[[200.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 1.0]]]
        ),
    }
    delta = source_pixel_delta(prediction, batch)
    np.testing.assert_allclose(delta.detach().numpy(), 2, atol=1e-7)
    loss = objective_loss([prediction], batch, "point-mse")
    assert float(loss.detach()) == pytest.approx(8)
    loss.backward()
    assert prediction.grad[:, :2].abs().sum() > 0
    assert prediction.grad[:, 2:].abs().sum() == 0

    with pytest.raises(ValueError, match="objective"):
        objective_loss([prediction], batch, "unknown")

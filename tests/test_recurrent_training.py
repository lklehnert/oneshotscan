import numpy as np
import pytest
import torch

from oneshotscan.data.foreground import ForegroundPages
from oneshotscan.geometry.recurrent import RecurrentMapConfig
from oneshotscan.geometry.map_training import (
    coordinate_targets,
    fold_weights,
    mapping_loss,
    validate_native_grid,
)


def coordinate_batch(dtype=torch.float32):
    row, column = torch.meshgrid(
        torch.linspace(0, 1, 13, dtype=dtype),
        torch.linspace(0, 1, 9, dtype=dtype),
        indexing="ij",
    )
    unit = torch.stack((column, row))[None]
    shape = torch.cat((unit - 0.5, torch.zeros_like(unit[:, :1])), dim=1)
    transform = torch.tensor([[[600.0, 0, 100], [0, 400, 50], [0, 0, 1]]], dtype=dtype)
    source = torch.einsum("bij,bjhw->bihw", transform[:, :2, :2], unit)
    source = source + transform[:, :2, 2, None, None]
    batch = {
        "canonical_xy": source.permute(0, 2, 3, 1),
        "canonical_xyz": shape.permute(0, 2, 3, 1),
        "unit_to_photo": transform,
        "photo_hw": torch.tensor([[640, 960]]),
    }
    return batch, unit, shape


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_targets_invert_crop_transform_and_retain_relative_shape(dtype):
    batch, expected_xy, expected_shape = coordinate_batch(dtype)
    actual_xy, actual_shape, source_scale = coordinate_targets(batch, (13, 9))

    # The affine solve can round the unit endpoint by one machine epsilon.
    torch.testing.assert_close(
        actual_xy, expected_xy, rtol=0, atol=torch.finfo(dtype).eps
    )
    torch.testing.assert_close(actual_shape, expected_shape, rtol=0, atol=0)
    torch.testing.assert_close(
        source_scale, torch.tensor([[[200.0, 0], [0, 200]]], dtype=dtype)
    )


def test_source_frame_loss_uses_both_affine_axes():
    batch, unit, shape = coordinate_batch()
    transform = torch.tensor([[[0.0, -400, 550], [600, 0, 20], [0, 0, 1]]])
    source = torch.einsum("bij,bjhw->bihw", transform[:, :2, :2], unit)
    source = source + transform[:, :2, 2, None, None]
    batch["canonical_xy"] = source.permute(0, 2, 3, 1)
    batch["unit_to_photo"] = transform
    actual_xy, actual_shape, scale = coordinate_targets(batch, (13, 9))
    torch.testing.assert_close(actual_xy, unit, rtol=0, atol=3e-7)
    torch.testing.assert_close(actual_shape, shape)
    expected = torch.tensor([[[0.0, -400 / 3], [300, 0]]])
    torch.testing.assert_close(scale, expected)


def test_mapping_loss_has_finite_gradients_and_measures_source_displacement():
    batch, unit, shape = coordinate_batch()
    exact = torch.cat((unit, shape), dim=1).requires_grad_()
    minimum, _ = mapping_loss([exact], batch)
    shifted = torch.cat((unit + 0.01, shape), dim=1).requires_grad_()
    loss, parts = mapping_loss([exact, shifted], batch)
    loss.backward()
    assert loss > minimum
    assert parts["position_320eq"] > 1
    assert shifted.grad is not None
    assert torch.isfinite(shifted.grad).all()
    assert shifted.grad[:, :2].abs().sum() > 0
    assert set(parts) == {
        "position_320eq",
        "tail_320eq",
        "increments_320eq",
        "relative_shape",
    }


def test_fold_weights_preserve_all_nodes_and_emphasize_normal_changes():
    _, unit, flat = coordinate_batch()
    folded = flat.clone()
    folded[:, 2] = 2 * torch.relu(unit[:, 0] - 0.5)
    flat_weights = fold_weights(flat)
    folded_weights = fold_weights(folded)
    torch.testing.assert_close(flat_weights, torch.ones_like(flat_weights))
    assert torch.isfinite(folded_weights).all()
    assert folded_weights.min() >= 1
    assert folded_weights.max() <= 5
    assert folded_weights.max() > 2


@pytest.mark.parametrize("isotropic", [False, True])
def test_foreground_proportion_augmentation_is_explicit_and_opt_in(
    monkeypatch, isotropic
):
    import oneshotscan.data.foreground as foreground

    calls = []

    class Pages:
        entries = [{"id": "capture", "source_dataset": "doc3d"}]
        samples = [{"xyz": np.zeros((3, 3, 3))}]

        def composition(self, index, **arguments):
            calls.append(arguments)
            image = np.zeros((32, 32, 3))
            support = np.ones((32, 32), dtype=bool)
            geometry = {"material_uv": image[..., :2], "support": support}
            return image, support, np.zeros((3, 3, 2)), geometry

    monkeypatch.setattr(foreground, "foreground_supervision", lambda *a, **k: {})
    pages = ForegroundPages.__new__(ForegroundPages)
    pages.pages = Pages()
    pages.boundary = None
    pages.input_size = 128
    pages.isotropic_augmentation = isotropic
    result = pages.item(0)
    expected = {"return_geometry": True}

    if isotropic:
        expected["isotropic_augmentation"] = True

    assert calls == [expected]
    assert result["source_dataset"] == "doc3d"
    assert result["rejected"] is False


def test_foreground_proportion_flag_rejects_nonboolean_before_io():
    with pytest.raises(ValueError, match="must be a boolean"):
        ForegroundPages("missing", "train", isotropic_augmentation=1)


def test_native_grid_selection_scores_all_126_and_penalizes_failures(monkeypatch):
    import oneshotscan.geometry.map_training as training

    row, column = np.meshgrid(
        np.linspace(5, 26, 3), np.linspace(6, 41, 3), indexing="ij"
    )
    reference = np.stack((column, row), axis=-1)
    current_index = [0]
    boundary_calls = []

    class Model:
        config = RecurrentMapConfig(input_size=128, grid_rows=3, grid_cols=3)

        def eval(self):
            return self

    class Pages:
        entries = [{"id": str(index)} for index in range(126)]

        def __len__(self):
            return len(self.entries)

    def compose(pages, index, root, *, isotropic_augmentation):
        assert isotropic_augmentation is True
        current_index[0] = index
        return np.zeros((32, 48, 3)), None, reference, {}

    def boundary(model, photo):
        boundary_calls.append(photo.shape)
        return {"predicted": True}

    def predict(model, photo, predicted_boundary):
        assert predicted_boundary == {"predicted": True}

        if current_index[0] == 5:
            raise ValueError("Unusable predicted foreground")

        grid = reference + [1, 0]

        if current_index[0] == 9:
            grid = grid[:, ::-1]

        return {"xy": grid}

    monkeypatch.setattr(training, "native_validation_composition", compose)
    monkeypatch.setattr(training, "predict_boundary", boundary)
    monkeypatch.setattr(training, "predict_backward_map", predict)
    report = validate_native_grid(Model(), object(), Pages(), "unused")
    assert len(boundary_calls) == 126
    assert report["captures"] == 126
    assert report["rejected"] == 2
    assert len(report["per_sample"]) == 126
    assert report["source_px_all_captures"]["median"] == pytest.approx(1)
    assert report["source_px_all_captures"]["p95"] == pytest.approx(1)
    assert report["source_px_all_captures"]["maximum"] == pytest.approx(
        np.hypot(32, 48)
    )
    assert report["320eq_px_all_captures"]["median"] == pytest.approx(320 / 48)
    assert report["qualifies_end_to_end_target"] is False


def test_native_grid_selection_refuses_a_smaller_capture_set():
    with pytest.raises(ValueError, match="all 126 captures"):
        validate_native_grid(None, None, [], "unused")


@pytest.mark.parametrize(
    "architecture",
    ["recurrent", "unet", "unet-forward", "paper-attention", "fold-regions"],
)
def test_short_training_uses_the_actual_checkpoint_and_resume_api(
    monkeypatch, tmp_path, architecture
):
    from types import SimpleNamespace

    import oneshotscan.geometry.map_training as training

    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    checked_native_indices = []

    class Foregrounds:
        def __init__(self, manifest, split, **settings):
            assert split == "train"
            assert settings["isotropic_augmentation"] is True
            assert settings["boundary_device"] == "cuda"
            self.boundary = object()
            self.pages = SimpleNamespace(
                entries=[
                    {"id": "doc", "geometry_id": "doc-mesh", "source_dataset": "doc3d"},
                    {
                        "id": "uv",
                        "geometry_id": "uv-train",
                        "source_dataset": "uvdoc-raw",
                    },
                ],
                rng=np.random.default_rng(743),
            )

        def __len__(self):
            return len(self.pages.entries)

        def __getitem__(self, index):
            values, _, _ = coordinate_batch()
            entry = self.pages.entries[index]
            row, column = torch.meshgrid(
                torch.linspace(0, 1, 128), torch.linspace(0, 1, 128), indexing="ij"
            )
            return {
                **{key: value[0] for key, value in values.items()},
                "material_uv": torch.stack((column, row)),
                "label_support": torch.ones(1, 128, 128, dtype=torch.bool),
                "image": torch.full(
                    (3, 128, 128), 0.5 + self.pages.rng.uniform(0, 0.01)
                ),
                "mask": torch.ones(1, 128, 128),
                "id": entry["id"],
                "source_dataset": entry["source_dataset"],
                "rejected": False,
            }

    class ValidationPages:
        def __init__(self, manifest, split, **settings):
            assert split == "validation"
            self.entries = [
                {"id": str(index), "geometry_id": "held-out-" + str(index)}
                for index in range(126)
            ]

        def __len__(self):
            return len(self.entries)

    def native_path(pages, index, root):
        checked_native_indices.append(index)

    def validate(*arguments):
        return {
            "captures": 126,
            "rejected": 0,
            "source_px_all_captures": {"median": 0.4, "p95": 1.1, "maximum": 2},
            "qualifies_end_to_end_target": False,
        }

    monkeypatch.setattr(training, "ForegroundPages", Foregrounds)
    monkeypatch.setattr(training, "RGBPages", ValidationPages)
    monkeypatch.setattr(training, "native_rgb_path", native_path)
    monkeypatch.setattr(training, "validate_native_grid", validate)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "set_per_process_memory_fraction", lambda value: None
    )
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [])
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self, *args, **kwargs: self)
    manifest = tmp_path / "manifest.json"
    boundary = tmp_path / "boundary.pt"
    manifest.write_text("fixture corpus")
    boundary.write_bytes(b"fixture boundary")
    output = tmp_path / "run"
    settings = {
        "steps": 2,
        "batch_size": 2,
        "input_size": 128,
        "iterations": 1,
        "architecture": architecture,
        "dense_channels": 16,
    }

    if architecture == "paper-attention":
        settings.update(
            attention_layers=1, attention_position="xy", coordinate_channels=True
        )

    try:
        initial = training.train_geometry(
            manifest, boundary, tmp_path, output, **settings
        )
        checkpoint = torch.load(output / "latest.pt", weights_only=True)
        assert checkpoint["schema"] == "oneshotscan-training-recovery-v1"
        assert checkpoint["step"] == 2
        assert checkpoint["summary"]["samples_seen"] == 4
        assert checkpoint["summary"]["seen_sources"] == {"doc3d": 2, "uvdoc-raw": 2}
        assert checkpoint["summary"]["seen_ids"] == ["doc", "uv"]
        assert checkpoint["scheduler"]["last_epoch"] == 2
        assert checkpoint["query_rng"] is None
        metadata_before = (output / "metadata.json").read_bytes()
        latest_before = (output / "latest.pt").read_bytes()
        recovered = training.train_geometry(
            manifest, boundary, tmp_path, output, resume=True, **settings
        )
    finally:
        torch.use_deterministic_algorithms(previous_deterministic)

    assert checked_native_indices == list(range(126)) * 2
    assert (output / "metadata.json").read_bytes() == metadata_before
    assert (output / "latest.pt").read_bytes() == latest_before
    assert recovered["samples_seen"] == initial["samples_seen"] == 4
    assert recovered["best_step"] == initial["best_step"] == 2
    assert recovered["best_raw_native_grid_p95_source_px"] == 1.1
    assert recovered["qualifies_end_to_end_target"] is False

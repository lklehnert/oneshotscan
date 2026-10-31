import inspect

import numpy as np
import pytest
import torch

from oneshotscan.evaluation.rgb_scanner import save_rgb_example
from oneshotscan.geometry.camera_sheet_model import (
    CAMERA_SHEET_SCHEMA,
    CameraSheetConfig,
    CameraSheetNet,
    project_sheet_tensor,
)
from oneshotscan.geometry.resample import resample
from oneshotscan.pipeline.camera_sheet_scanner import CameraSheetScanner


@pytest.fixture
def scanner(tmp_path):
    config = CameraSheetConfig(
        image_edge=64,
        encoder_width=4,
        latent_width=32,
        decoder_width=8,
        grid_hw=(9, 7),
    )
    model = CameraSheetNet(config)

    with torch.no_grad():
        for head in (model.sheet_head, model.height_head, model.camera_head):
            head.weight.zero_()
            head.bias.zero_()

    checkpoint = tmp_path / "camera-sheet.pt"
    torch.save(
        {
            "schema": CAMERA_SHEET_SCHEMA,
            "config": model.configuration(),
            "model": model.state_dict(),
            "step": 0,
            "identity": {"initialization": "from scratch; test fixture"},
        },
        checkpoint,
    )
    return CameraSheetScanner(checkpoint, maximum_output_edge=128)


def photo():
    return np.random.default_rng(7193).random((120, 160, 3), dtype=np.float32)


def test_complete_projected_sheet_uses_only_rgb_and_replays_source(scanner):
    source = photo()
    result = scanner.scan(source)
    grid = result["grid"]["xy"]
    corners = grid[[0, 0, -1, -1], [0, -1, -1, 0]]
    np.testing.assert_allclose(
        corners,
        [[19.5, 14.5], [139.5, 14.5], [139.5, 104.5], [19.5, 104.5]],
        atol=2e-5,
    )
    assert grid.shape == (9, 7, 2)
    assert result["aspect"]["width_over_height"] == pytest.approx(1)
    assert result["diagnostics"]["geometry_annotation_access"] is False
    assert result["diagnostics"]["supplied_camera_calibration"] is False
    assert result["diagnostics"]["timing_ms"]["geometry_total"] > 0
    assert list(inspect.signature(scanner.scan).parameters) == ["photo"]
    assert scanner.receipt["boundary"].startswith("perimeter of the RGB-inferred")

    restored = result["restoration"]
    replay = resample(source, restored.backward)
    np.testing.assert_array_equal(replay.image, restored.result.image)
    assert restored.backward.valid.all()
    assert max(restored.result.image.shape[:2]) <= 128
    assert np.isfinite(restored.illumination).all()
    assert np.isfinite(restored.corrected).all()


def test_saved_surface_and_camera_reproduce_every_inferred_source_node(
    scanner, tmp_path
):
    source = photo()
    result = scanner.scan(source)
    output = tmp_path / "example"
    save_rgb_example(output, source, result)

    with np.load(output / "geometry.npz", allow_pickle=False) as saved:
        sheet = torch.from_numpy(saved["inferred_sheet_xyz"]).permute(2, 0, 1)[None]
        camera = torch.from_numpy(saved["inferred_camera_3x4"])[None]
        normalized, depth = project_sheet_tensor(sheet, camera)
        projected = normalized[0].permute(1, 2, 0).numpy()
        projected = (projected + 1) * np.array(source.shape[1::-1]) / 2 - 0.5
        np.testing.assert_allclose(projected, saved["grid"], atol=1e-5)
        np.testing.assert_allclose(depth[0], saved["inferred_camera_depth"], atol=1e-7)
        np.testing.assert_array_equal(
            saved["backward_valid"], result["restoration"].backward.valid
        )


def fixed_prediction(scanner, monkeypatch, update):
    with torch.inference_mode():
        prediction = scanner.model(torch.zeros(1, 3, 64, 64))
        update(prediction)

    monkeypatch.setattr(scanner.model, "forward", lambda image: prediction)


def test_predicted_corner_orientation_rotates_surface_and_depth_together(
    scanner, monkeypatch
):
    def turn(prediction):
        for key in ("grid", "sheet", "depth"):
            prediction[key] = torch.rot90(prediction[key], 1, dims=(-2, -1))

    fixed_prediction(scanner, monkeypatch, turn)
    result = scanner.scan(photo())
    assert result["diagnostics"]["orientation_quarter_turns"] == 3
    assert result["grid"]["xy"].shape == (9, 7, 2)
    parameters = result["geometry_parameters"]
    assert parameters["inferred_sheet_xyz"].shape == (9, 7, 3)
    np.testing.assert_allclose(parameters["inferred_camera_depth"], 1)


@pytest.mark.parametrize("value", [0.0, -1.0, 0.05])
def test_nonpositive_or_near_camera_depth_is_rejected(scanner, monkeypatch, value):
    fixed_prediction(
        scanner,
        monkeypatch,
        lambda prediction: prediction["depth"].fill_(value),
    )

    with pytest.raises(ValueError, match="depth limit"):
        scanner.scan(photo())


def test_nonfinite_geometry_is_rejected_without_cropping(scanner, monkeypatch):
    fixed_prediction(
        scanner,
        monkeypatch,
        lambda prediction: prediction["sheet"].fill_(float("nan")),
    )

    with pytest.raises(ValueError, match="nonfinite"):
        scanner.scan(photo())


def test_unsupported_material_cells_remain_invalid(scanner, monkeypatch):
    def outside(prediction):
        prediction["grid"][:, 0] += 0.6

    fixed_prediction(scanner, monkeypatch, outside)
    result = scanner.scan(photo())
    assert result["grid"]["xy"][..., 0].max() > 159
    assert not result["restoration"].backward.valid.all()
    assert result["diagnostics"]["valid_fraction"] < 1


@pytest.mark.parametrize("shape", [(120, 160), (120, 160, 4)])
def test_non_rgb_inputs_are_rejected(scanner, shape):
    with pytest.raises(ValueError, match="RGB|channels"):
        scanner.scan(np.zeros(shape, dtype=np.float32))


def test_foreign_checkpoint_is_rejected_before_model_construction(tmp_path):
    checkpoint = tmp_path / "foreign.pt"
    torch.save({"schema": "another-geometry-family"}, checkpoint)

    with pytest.raises(ValueError, match="camera-coupled"):
        CameraSheetScanner(checkpoint)

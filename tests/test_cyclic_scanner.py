from dataclasses import asdict
import inspect
import json

import numpy as np
import pytest
import torch

from oneshotscan.data.joint_potential_data import stream_hash
from oneshotscan.geometry.cyclic_equivariance import (
    CyclicConfig,
    CyclicPageMap,
    cyclic_objective,
    rotate_mapping,
    save_cyclic_model,
)
from oneshotscan.geometry.cyclic_preprocessing import (
    NORMALIZATION,
    corner_to_extent,
    extent_to_native,
    prepare_images,
)
from oneshotscan.geometry.resample import resample
from oneshotscan.pipeline.cyclic_scanner import CyclicScanner


@pytest.fixture(params=["cyclic", "conventional-control"])
def checkpoint(tmp_path, request):
    config = CyclicConfig(input_edge=65, grid_edge=9, mode=request.param)
    model = CyclicPageMap(config)

    with torch.no_grad():
        model.geometry.weight.zero_()
        model.aspect.weight.zero_()

    path = tmp_path / "model.pt"
    save_cyclic_model(path, model)
    summary = {
        "schema": "oneshotscan-cyclic-corpus-v1",
        "complete": True,
        "normalization": NORMALIZATION,
        "model_sha256": stream_hash(path),
        "identity": {
            "normalization": NORMALIZATION,
            "configuration": asdict(config),
            "training_validation_capture_overlap": 0,
            "steps": 2,
        },
        "completed_steps": 2,
        "training_captures_by_source": {"doc3d": 1, "uvdoc-raw": 1},
        "seen_training_ids_by_source": {"doc3d": 1, "uvdoc-raw": 1},
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    return path


def test_rgb_only_source_axes_and_pixel_exact_replay(checkpoint):
    scanner = CyclicScanner(checkpoint, maximum_output_edge=128)
    source = np.random.default_rng(1).random((120, 180, 3), dtype=np.float32)
    result = scanner.scan(source)
    corners = result["grid"]["xy"][[0, 0, -1, -1], [0, -1, -1, 0]]
    expected = np.array([[0.15, 0.15], [0.85, 0.15], [0.85, 0.85], [0.15, 0.85]])
    np.testing.assert_allclose(corners, expected * [180, 120] - 0.5, atol=2e-5)
    assert list(inspect.signature(scanner.scan).parameters) == ["photo"]
    assert result["diagnostics"]["geometry_annotation_access"] is False
    assert result["aspect"]["width_over_height"] == pytest.approx(1)
    restored = result["restoration"]
    replay = resample(source, restored.backward)
    np.testing.assert_array_equal(replay.image, restored.result.image)
    assert np.isfinite(restored.corrected).all()
    assert np.isfinite(restored.illumination).all()
    assert result["diagnostics"]["timing_ms"]["geometry_total"] > 0


@pytest.mark.parametrize(
    "defect", ["hash", "normalization", "split", "incomplete", "coverage"]
)
def test_missing_or_incompatible_corpus_receipt_fails_closed(checkpoint, defect):
    path = checkpoint.with_name("summary.json")
    receipt = json.loads(path.read_text())

    if defect == "hash":
        receipt["model_sha256"] = "changed"
    elif defect == "normalization":
        receipt["normalization"] = "corner coordinates"
    elif defect == "split":
        receipt["identity"]["training_validation_capture_overlap"] = 1
    elif defect == "incomplete":
        receipt["complete"] = False
    else:
        receipt["seen_training_ids_by_source"]["doc3d"] = 0

    path.write_text(json.dumps(receipt))

    with pytest.raises(ValueError, match="receipt"):
        CyclicScanner(checkpoint)


def test_no_clamping_of_invalid_model_predictions(checkpoint, monkeypatch):
    scanner = CyclicScanner(checkpoint)
    prediction = (torch.full((1, 9, 9, 2), float("nan")), torch.zeros(1))
    monkeypatch.setattr(scanner.model, "forward", lambda image: prediction)

    with pytest.raises(ValueError, match="nonfinite"):
        scanner.scan(np.zeros((120, 180, 3), dtype=np.float32))


def test_pixel_extent_roundtrip_uses_pixel_centers():
    corners = np.array([[0, 0], [1, 1], [0.237, 0.681]])
    extent = corner_to_extent(corners)
    np.testing.assert_allclose(extent_to_native(extent, (640, 640)), corners * 639)
    expected = (corners * 639 + 0.5) * np.array([1900, 1100]) / 640 - 0.5
    np.testing.assert_allclose(extent_to_native(extent, (1100, 1900)), expected)


def test_shared_resize_commutes_with_quarter_turns():
    generator = torch.Generator().manual_seed(71)
    images = torch.rand(2, 3, 128, 192, generator=generator)
    resized = prepare_images(images, 65)
    rotated = prepare_images(torch.rot90(images, 1, dims=(-2, -1)), 65)
    torch.testing.assert_close(
        rotated, torch.rot90(resized, 1, dims=(-2, -1)), atol=4e-6, rtol=1e-6
    )


def test_pixel_extent_action_and_loss_units():
    mapping = torch.rand(1, 9, 9, 2)
    extent = (mapping * 639 + 0.5) / 640
    torch.testing.assert_close(
        rotate_mapping(extent, 1), (rotate_mapping(mapping, 1) * 639 + 0.5) / 640
    )
    target = torch.full((1, 9, 9, 2), 0.5)
    prediction = (target + torch.tensor([1 / 640, 0]), torch.zeros(1))
    loss, _ = cyclic_objective(prediction, target, torch.zeros(1), coordinate_scale=640)
    assert float(loss) == pytest.approx(1, abs=3e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_full513_deterministic_preprocessing_and_backpropagation():
    model = CyclicPageMap(CyclicConfig(input_edge=513)).cuda()
    image = prepare_images(torch.rand(1, 3, 512, 512, device="cuda"), 513)
    prediction = model(image)
    loss = prediction[0].square().mean() + prediction[1].square().mean()
    loss.backward()
    assert torch.isfinite(model.lift[0].weight.grad).all()

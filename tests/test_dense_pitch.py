from dataclasses import replace
from pathlib import Path
import shutil

import numpy as np
import pytest

from oneshotscan.markers.local_pitch import interior_pitch_supervision


def dense_config():
    from oneshotscan.markers.model import DetectorConfig

    return DetectorConfig(
        rows=2,
        cols=3,
        image_size=64,
        feature_channels=8,
        context_dilations=(1, 2),
        architecture="pyramid",
        topology_output="dense-pitch",
    )


def test_dense_supervision_excludes_contour_adjusted_boundary_derivatives():
    row, column = np.meshgrid(np.arange(89), np.arange(61), indexing="ij")
    dense = np.stack((3 * column, 2 * row), axis=-1).astype(float)
    dense[[0, -1]] = 10000
    dense[:, [0, -1]] = 10000
    rows = np.arange(9) * 10 + 4
    columns = np.arange(7) * 9 + 3
    xy, vectors, mask = interior_pitch_supervision(
        dense, rows, columns, (256, 256), (512, 512)
    )

    assert xy.shape == (4845, 2)
    assert vectors.shape == (4845, 4)
    assert mask.shape == (4845, 2)
    assert mask.all()
    np.testing.assert_allclose(xy[0], [12.5, 8.5])
    np.testing.assert_allclose(vectors, np.tile([54, 0, 0, 40], (4845, 1)))

    with pytest.raises(ValueError, match="89x61"):
        interior_pitch_supervision(dense[:-1], rows, columns, (256, 256), (512, 512))


def test_tensor_field_bilinear_values_border_replication_and_gradients():
    torch = pytest.importorskip("torch")

    from oneshotscan.markers.model import sample_tensor_field

    field = torch.tensor([[[[0.0, 2.0], [4.0, 6.0]]]], requires_grad=True)
    xy = torch.tensor([[[1.5, 1.5], [-0.5, -0.5], [3.5, 3.5]]])
    values = sample_tensor_field(field, xy, (4, 4))

    torch.testing.assert_close(values, torch.tensor([[[3.0], [0.0], [6.0]]]))
    values[0, 0].backward()
    torch.testing.assert_close(field.grad, torch.full_like(field, 0.25))


def test_dense_forward_preserves_raw_field_and_decoder_uses_separate_node_view():
    torch = pytest.importorskip("torch")

    from oneshotscan.markers.model import TinyGridDetector, decode_torch

    config = dense_config()
    model = TinyGridDetector(config).eval()
    output = model(torch.zeros(1, 3, 64, 64))
    raw_field = output[3].clone()
    decoded = decode_torch(output, config)

    assert output[3].shape == (1, 4, 16, 16)
    assert decoded["pitch_field_px"].shape == (1, 4, 16, 16)
    assert decoded["neighbors_px"].shape == (1, 6, 4)
    torch.testing.assert_close(output[3], raw_field)
    torch.testing.assert_close(decoded["pitch_field_px"], raw_field * 64)

    with pytest.raises(ValueError, match="NCHW"):
        decode_torch((*output[:3], decoded["neighbors_px"]), config)


def dense_loss_inputs(device="cpu"):
    torch = pytest.importorskip("torch")

    from oneshotscan.markers.losses import make_targets

    config = dense_config()
    xy = torch.tensor(
        [[[10, 10], [30, 10], [50, 10], [10, 50], [30, 50], [50, 50]]],
        device=device,
        dtype=torch.float32,
    )
    visible = torch.ones(1, 6, dtype=torch.bool, device=device)
    coordinates = torch.linspace(8.5, 52.5, 4, device=device)
    row, column = torch.meshgrid(coordinates, coordinates, indexing="ij")
    pitch_xy = torch.stack((column, row), dim=-1).reshape(1, -1, 2)
    vectors = xy.new_tensor([8.0, 0.0, 0.0, 12.0])
    kwargs = {
        "neighbor_targets": vectors.expand(1, 6, 4),
        "neighbor_mask": torch.ones(1, 6, 2, dtype=torch.bool, device=device),
        "pitch_xy": pitch_xy,
        "pitch_vectors": vectors.expand(1, 16, 4),
        "pitch_mask": torch.ones(1, 16, 2, dtype=torch.bool, device=device),
    }
    target = make_targets(xy, visible, config, **kwargs)
    return config, xy, visible, kwargs, target


def test_dense_loss_supervises_field_away_from_heatmap_peak_samples():
    torch = pytest.importorskip("torch")

    from oneshotscan.markers.losses import detector_loss
    from oneshotscan.markers.model import TinyGridDetector

    config, _, _, _, target = dense_loss_inputs()
    model = TinyGridDetector(config)
    output = model(torch.rand(1, 3, 64, 64))
    output[3].retain_grad()
    loss, components = detector_loss(output, target, config)
    loss.backward()

    assert torch.isfinite(loss)
    assert components["topology"] > 0
    assert components["neighbor_consistency"] == 0
    assert torch.isfinite(model.topology_head.weight.grad).all()
    assert model.topology_head.weight.grad.abs().sum() > 0
    assert (output[3].grad.abs().sum(dim=1) > 0).sum() > config.spec.count


def test_dense_target_mask_sanitizes_missing_queries_and_rejects_missing_labels():
    torch = pytest.importorskip("torch")

    from oneshotscan.markers.losses import make_targets

    config, xy, visible, kwargs, _ = dense_loss_inputs()
    kwargs["pitch_xy"][0, 0] = torch.nan
    target = make_targets(xy, visible, config, **kwargs)

    assert torch.isfinite(target["pitch_xy"]).all()
    assert not target["pitch_mask"][0, 0].any()

    with pytest.raises(ValueError, match="Dense pitch requires"):
        make_targets(
            xy,
            visible,
            config,
            neighbor_targets=kwargs["neighbor_targets"],
            neighbor_mask=kwargs["neighbor_mask"],
        )


def test_dense_prediction_scales_field_vectors_to_native_image_units():
    torch = pytest.importorskip("torch")

    from oneshotscan.markers.model import TinyGridDetector, predict

    config = dense_config()
    model = TinyGridDetector(config).eval()
    bias = torch.tensor([0.01, 0.02, 0.03, 0.04])

    with torch.no_grad():
        model.topology_head.weight.zero_()
        model.topology_head.bias.copy_(bias)

    result = predict(model, np.zeros((128, 192, 3), dtype=np.float32))
    expected = bias.numpy() * [192, 128, 192, 128]

    assert result["pitch_field_px"].shape == (4, 16, 16)
    assert result["neighbors_px"].shape == (6, 2, 2)
    np.testing.assert_allclose(result["pitch_field_px"][:, 0, 0], expected)
    np.testing.assert_allclose(result["neighbors_px"][0].reshape(4), expected)


def test_dense_dataset_and_evaluator_use_actual_uvdoc_dense_labels(tmp_path):
    pytest.importorskip("torch")

    from oneshotscan.markers.augmentation import fixed_validation_exposure
    from oneshotscan.data.io import read_manifest, write_json
    from oneshotscan.markers.model import TinyGridDetector
    from oneshotscan.markers.train import GridDataset, evaluate_detector

    project = Path(__file__).resolve().parents[1]
    manifest = project / "data/uvdoc-coded-development-512/manifest.json"

    if not manifest.is_file():
        pytest.skip("Real UVDoc development captures are not installed")

    entry = next(
        entry for entry in read_manifest(manifest) if entry["split"] == "validation"
    )
    shutil.copyfile(manifest.parent / entry["path"], tmp_path / "capture.npz")
    annotation_root = tmp_path / "dense_annotations"
    annotation_root.mkdir()
    annotation_name = entry["id"] + ".npz"
    shutil.copyfile(
        manifest.parent / "dense_annotations" / annotation_name,
        annotation_root / annotation_name,
    )
    subset = tmp_path / "manifest.json"
    write_json(
        subset,
        {"schema_version": 1, "samples": [{**entry, "path": "capture.npz"}]},
    )
    config = replace(dense_config(), rows=9, cols=7, image_size=512)
    dataset = GridDataset(subset, "validation", config, degraded_validation=True)
    original = dataset.samples[0]
    received = []

    def predictor(image):
        received.append(image.copy())
        return {
            "xy": original.xy.copy(),
            "confidence": np.ones(config.spec.count),
            "pitch_field_px": np.zeros((4, 128, 128), dtype=np.float32),
        }

    report = evaluate_detector(TinyGridDetector(config), dataset, predictor=predictor)
    batch = dataset[0]

    assert batch["pitch_xy"].shape == (4845, 2)
    assert batch["pitch_vectors"].shape == (4845, 4)
    assert batch["pitch_mask"].shape == (4845, 2)
    assert report["summary"]["dense_pitch_relative_median"] == 1.0
    assert report["summary"]["dense_pitch_relative_p95"] == 1.0
    assert report["summary"]["dense_pitch_evaluated_vectors"] == 9690
    np.testing.assert_array_equal(
        received[0], fixed_validation_exposure(original.image)
    )
    np.testing.assert_array_equal(dataset.samples[0].image, original.image)


def test_dense_mode_exports_integer_field_and_runs_same_decoder(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tensorflow")

    from oneshotscan.markers.export import (
        TFLiteRunner,
        export_onnx,
        export_tflite,
        validate_onnx,
    )
    from oneshotscan.markers.model import TinyGridDetector

    config = dense_config()
    model = TinyGridDetector(config).eval()
    rng = np.random.default_rng(4)
    images = [rng.random((1, 64, 64, 3), dtype=np.float32) for _ in range(4)]
    onnx = tmp_path / "dense.onnx"
    export_onnx(model, onnx)
    parity = validate_onnx(model, onnx, images[:2])
    integer = tmp_path / "dense.tflite"
    report = export_tflite(model, integer, images)
    runner = TFLiteRunner(integer)
    output = runner(images[0])
    prediction = runner.predict(images[0][0], config)

    assert max(parity["max_absolute_errors"].values()) < 2e-4
    assert report["graph_audit"]["integer_io"]
    assert report["graph_audit"]["float_tensor_count"] == 0
    assert output["neighbors"].shape == (1, 4, 16, 16)
    assert prediction["pitch_field_px"].shape == (4, 16, 16)
    assert prediction["neighbors_px"].shape == (6, 2, 2)


def test_dense_selection_and_spatial_anchor_contracts_are_explicit():
    pytest.importorskip("torch")

    from oneshotscan.cli import parser
    from oneshotscan.markers.train import TrainingConfig, train_detector

    config = dense_config()
    training = TrainingConfig(selection_metric="worst_photometric_pitch_relative_p95")
    args = parser().parse_args(
        [
            "train",
            "--manifest",
            "unused",
            "--output",
            "unused",
            "--topology-output",
            "dense-pitch",
            "--selection-metric",
            "worst_photometric_pitch_relative_p95",
        ]
    )

    assert args.topology_output == "dense-pitch"
    assert args.selection_metric == training.selection_metric

    with pytest.raises(ValueError, match="separate modes"):
        replace(config, anchor_guidance=True)

    with pytest.raises(ValueError, match="Dense-pitch selection"):
        train_detector(
            "unused", "unused", replace(config, topology_output="global"), training
        )


def test_dense_sampling_backward_is_deterministic_on_actual_cuda():
    torch = pytest.importorskip("torch")

    from oneshotscan.markers.losses import detector_loss
    from oneshotscan.markers.model import TinyGridDetector

    if not torch.cuda.is_available():
        pytest.skip("CUDA runtime required")

    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        config, _, _, _, target = dense_loss_inputs("cuda")
        model = TinyGridDetector(config).to("cuda")
        output = model(torch.rand(1, 3, 64, 64, device="cuda"))
        loss, _ = detector_loss(output, target, config)
        loss.backward()

        assert torch.isfinite(model.topology_head.weight.grad).all()
        assert model.topology_head.weight.grad.abs().sum() > 0
    finally:
        torch.use_deterministic_algorithms(previous)

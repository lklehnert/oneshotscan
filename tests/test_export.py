import numpy as np
import pytest

pytest.importorskip("torch")

from oneshotscan.markers.export import (
    TFLiteRunner,
    export_onnx,
    export_tflite,
    quantization_drift,
    validate_onnx,
)
from oneshotscan.markers.model import DetectorConfig, TinyGridDetector


def export_model():
    config = DetectorConfig(
        rows=2,
        cols=2,
        image_size=64,
        feature_channels=8,
        context_dilations=(1, 2),
    )
    return TinyGridDetector(config).eval()


def representative_images():
    rng = np.random.default_rng(5)
    return [rng.random((1, 64, 64, 3), dtype=np.float32) for _ in range(6)]


def test_onnx_runtime_matches_pytorch(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    model = export_model()
    path = tmp_path / "detector.onnx"
    export_onnx(model, path)
    report = validate_onnx(model, path, representative_images()[:2])

    assert report["samples"] == 2
    assert max(report["max_absolute_errors"].values()) < 2e-4


def test_tflite_is_integer_only_and_runs_same_output_contract(tmp_path):
    pytest.importorskip("tensorflow")
    model = export_model()
    path = tmp_path / "detector.int8.tflite"
    images = representative_images()
    report = export_tflite(model, path, images)
    runner = TFLiteRunner(path)
    output = runner(images[0])
    drift = quantization_drift(model, runner, images[-2:])

    assert report["graph_audit"]["integer_io"]
    assert report["graph_audit"]["float_tensor_count"] == 0
    assert output["heatmaps"].shape == (1, 4, 8, 8)
    assert output["offsets"].shape == (1, 8, 8, 8)
    assert output["confidence_logits"].shape == (1, 4)
    assert output["neighbors"].shape == (1, 4, 4)
    assert np.isfinite(drift["coordinate_p95_drift_px"])

    timing = runner.benchmark(images[0], warmup=1, repeats=2)

    assert timing["median_ms"] > 0.0
    assert runner(images[0])["heatmaps"].shape == (1, 4, 8, 8)


def test_quantization_gate_catches_rare_large_coordinate_changes():
    import torch

    from oneshotscan.markers.export import OUTPUT_NAMES

    config = DetectorConfig(
        rows=4,
        cols=7,
        image_size=64,
        feature_channels=8,
        context_dilations=(1,),
    )
    model = TinyGridDetector(config).eval()
    image = representative_images()[0]

    class SingleNodeJump:
        def __call__(self, values):
            tensor = torch.from_numpy(
                np.ascontiguousarray(values.transpose(0, 3, 1, 2))
            )

            with torch.no_grad():
                output = model(tensor)

            result = {
                name: value.numpy().copy()
                for name, value in zip(OUTPUT_NAMES, output, strict=True)
            }
            previous = np.unravel_index(np.argmax(result["heatmaps"][0, 0]), (8, 8))
            target = (0 if previous[0] > 3 else 7, 0 if previous[1] > 3 else 7)
            result["heatmaps"][0, 0] = -100.0
            result["heatmaps"][0, 0, target[0], target[1]] = 100.0
            return result

    report = quantization_drift(model, SingleNodeJump(), [image])

    assert report["coordinate_p95_drift_px"] < 1.0
    assert report["coordinate_max_drift_px"] > 8.0
    assert report["quality_gate"] == "fail"


def test_nonfinite_export_outputs_cannot_pass_parity(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import torch

    model = export_model()

    with torch.no_grad():
        model.heatmap_head.weight.fill_(float("nan"))

    path = tmp_path / "nonfinite.onnx"
    export_onnx(model, path)

    with pytest.raises(ValueError, match="nonfinite"):
        validate_onnx(model, path, representative_images()[:1])

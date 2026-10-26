from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oneshotscan.cli import _train, parser
from oneshotscan.markers.model import DetectorConfig, TinyGridDetector, save_checkpoint
from oneshotscan.markers.resolution import scaled_context_dilations
from oneshotscan.markers.train import TrainingConfig, validate_transfer_configuration


def test_context_scaling_rounds_half_up_and_keeps_small_dilations_positive():
    source = (1, 2, 4, 8, 16, 32)

    assert scaled_context_dilations(source, 512, 1200) == (2, 5, 9, 19, 38, 75)
    assert scaled_context_dilations(source, 512, 768) == (2, 3, 6, 12, 24, 48)
    assert scaled_context_dilations(source, 512, 512) == source
    assert scaled_context_dilations(source, 512, 32) == (1, 1, 1, 1, 1, 2)

    for dilations, before, after in (
        ((), 512, 1200),
        ((0,), 512, 1200),
        ((1.5,), 512, 1200),
        ((True,), 512, 1200),
        ((1,), 0, 1200),
        ((1,), 512, 1200.5),
    ):
        with pytest.raises(ValueError, match="positive integers"):
            scaled_context_dilations(dilations, before, after)


def test_scaled_transfer_is_explicit_and_other_architecture_changes_stay_rejected():
    initial = DetectorConfig(architecture="pyramid")
    larger = replace(initial, image_size=1200)
    scaled = replace(larger, context_dilations=(2, 5, 9, 19, 38, 75))
    ordinary = TrainingConfig(
        native_input=True, initial_checkpoint="unused.pt", allow_resolution_change=True
    )
    context = replace(ordinary, scale_context_with_resolution=True)

    assert not validate_transfer_configuration(initial, larger, ordinary)
    assert not validate_transfer_configuration(initial, scaled, context)

    for target, options in (
        (scaled, ordinary),
        (larger, context),
        (replace(scaled, context_dilations=(2, 5, 9, 19, 38, 74)), context),
        (replace(scaled, feature_channels=64), context),
        (replace(scaled, rows=8), context),
        (larger, TrainingConfig()),
    ):
        with pytest.raises(ValueError, match="architecture must match"):
            validate_transfer_configuration(initial, target, options)

    with pytest.raises(ValueError, match="requires explicit resolution transfer"):
        TrainingConfig(scale_context_with_resolution=True)


def test_cli_derives_context_from_initializer_without_running_training(
    tmp_path, monkeypatch
):
    import oneshotscan.markers.train as training

    initial = TinyGridDetector(
        DetectorConfig(
            image_size=64,
            architecture="pyramid",
            feature_channels=8,
            context_dilations=(1, 3),
        )
    )
    checkpoint = tmp_path / "initializer.pt"
    save_checkpoint(checkpoint, initial, {})
    received = {}

    def training_spy(manifest, output, detector, options):
        received.update(detector=detector, options=options)
        return {
            "best_step": 0,
            "best_validation": None,
            "duration_seconds": 0,
            "resources": {},
        }

    monkeypatch.setattr(training, "train_detector", training_spy)
    arguments = parser().parse_args(
        [
            "train",
            "--manifest",
            "unused",
            "--output",
            "unused",
            "--initial-checkpoint",
            str(checkpoint),
            "--native-input",
            "--allow-resolution-change",
            "--scale-context-with-resolution",
            "--image-size",
            "128",
            "--architecture",
            "pyramid",
            "--feature-channels",
            "8",
        ]
    )
    _train(arguments)

    assert received["detector"].context_dilations == (2, 6)
    assert received["options"].scale_context_with_resolution
    assert not validate_transfer_configuration(
        initial.config, received["detector"], received["options"]
    )


def test_scaled_convolution_weights_transfer_strictly_and_export_exactly(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tensorflow")

    from oneshotscan.markers.export import (
        TFLiteRunner,
        export_onnx,
        export_tflite,
        validate_onnx,
    )

    source = DetectorConfig(
        rows=2,
        cols=2,
        image_size=32,
        feature_channels=8,
        architecture="pyramid",
        context_dilations=(1, 3),
    )
    target = replace(source, image_size=64, context_dilations=(2, 6))
    original = TinyGridDetector(source).eval()
    transferred = TinyGridDetector(target).eval()
    transferred.load_state_dict(original.state_dict(), strict=True)

    for key, value in original.state_dict().items():
        torch.testing.assert_close(transferred.state_dict()[key], value, rtol=0, atol=0)

    rng = np.random.default_rng(60)
    images = [rng.random((1, 64, 64, 3), dtype=np.float32) for _ in range(4)]
    onnx_path = tmp_path / "context.onnx"
    export_onnx(transferred, onnx_path)
    parity = validate_onnx(transferred, onnx_path, images[:2])
    integer_path = tmp_path / "context.tflite"
    audit = export_tflite(transferred, integer_path, images)
    result = TFLiteRunner(integer_path)(images[0])

    assert max(parity["max_absolute_errors"].values()) < 2e-4
    assert audit["graph_audit"]["float_tensor_count"] == 0
    assert result["heatmaps"].shape == (1, 4, 16, 16)

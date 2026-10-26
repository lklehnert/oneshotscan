from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.nn import functional as F

from oneshotscan.cli import parser
from oneshotscan.markers.losses import detector_loss, make_targets
from oneshotscan.markers.model import (
    DetectorConfig,
    TinyGridDetector,
    load_checkpoint,
    model_resources,
    save_checkpoint,
)
from oneshotscan.markers.train import (
    TrainingConfig,
    initialize_global_detail,
    validate_transfer_configuration,
)


def configurations():
    source = DetectorConfig(
        rows=2,
        cols=2,
        image_size=64,
        feature_channels=8,
        architecture="pyramid",
        context_dilations=(1, 2),
    )
    return source, replace(source, image_size=120, global_image_size=64)


def test_context_and_detail_have_independent_statistics_and_correct_pixel_paths():
    source, target = configurations()
    original = TinyGridDetector(source).eval()
    detailed = TinyGridDetector(target).eval()
    initialize_global_detail(detailed, original)
    image = torch.rand(1, 3, 120, 120)
    low_image = F.interpolate(image, (64, 64), mode="bilinear", align_corners=False)
    expected = F.interpolate(
        original.forward_features(low_image),
        (30, 30),
        mode="bilinear",
        align_corners=False,
    )
    received = {}

    def record_context(module, arguments):
        received["context"] = arguments[0].detach().clone()

    def record_detail(module, arguments):
        received["detail"] = arguments[0].detach().clone()

    first = detailed.stem.register_forward_pre_hook(record_context)
    second = detailed.detail_stem.register_forward_pre_hook(record_detail)

    try:
        actual = detailed.forward_features(image)
    finally:
        first.remove()
        second.remove()

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(received["context"], low_image, rtol=0, atol=0)
    torch.testing.assert_close(received["detail"], image, rtol=0, atol=0)
    assert detailed.coordinates.shape == (1, 2, 16, 16)
    assert detailed.anchor_coordinates.shape == (2, 30, 30)
    assert detailed.stem.norm is not detailed.detail_stem.norm
    assert (
        detailed.stem.conv.weight.data_ptr()
        != detailed.detail_stem.conv.weight.data_ptr()
    )

    for key, value in original.state_dict().items():
        torch.testing.assert_close(detailed.state_dict()[key], value, rtol=0, atol=0)

    with torch.no_grad():
        detailed.detail_stem.norm.running_mean.add_(1)

    torch.testing.assert_close(
        detailed.stem.norm.running_mean,
        original.stem.norm.running_mean,
        rtol=0,
        atol=0,
    )


def test_detail_projection_and_both_stems_receive_actual_detector_loss_gradients():
    source, target = configurations()
    detailed = TinyGridDetector(target)
    initialize_global_detail(detailed, TinyGridDetector(source))

    with torch.no_grad():
        detailed.detail_projection.weight.fill_(0.01)

    xy = torch.tensor([[[24.0, 24.0], [96.0, 24.0], [24.0, 96.0], [96.0, 96.0]]])
    labels = make_targets(xy, torch.ones(1, 4, dtype=torch.bool), target)
    output = detailed(torch.rand(1, 3, 120, 120))
    loss, _ = detector_loss(output, labels, target)
    loss.backward()

    assert output[0].shape == (1, 4, 30, 30)
    assert output[1].shape == (1, 2, 30, 30)

    for module in (
        detailed.stem.conv,
        detailed.detail_stem.conv,
        detailed.detail_projection,
        detailed.heatmap_head,
    ):
        assert torch.isfinite(module.weight.grad).all()
        assert module.weight.grad.abs().sum() > 0


def test_global_detail_configuration_and_transfer_are_explicit_and_strict():
    source, target = configurations()
    options = TrainingConfig(
        native_input=True,
        initial_checkpoint="unused.pt",
        allow_resolution_change=True,
        initialize_global_detail=True,
    )

    assert not validate_transfer_configuration(source, target, options)

    for config in (
        replace(target, global_image_size=32),
        replace(target, context_dilations=(2, 4)),
        replace(target, feature_channels=16),
    ):
        with pytest.raises(ValueError):
            validate_transfer_configuration(source, config, options)

    with pytest.raises(ValueError, match="architecture must match"):
        validate_transfer_configuration(
            source, target, replace(options, initialize_global_detail=False)
        )

    for size in (0, True, 48.0, 63, 120, 128):
        with pytest.raises(ValueError, match="smaller multiple of eight"):
            replace(target, global_image_size=size)

    with pytest.raises(ValueError, match="raw-RGB pyramid"):
        replace(target, architecture="legacy")

    with pytest.raises(ValueError, match="fixed context"):
        replace(options, scale_context_with_resolution=True)

    arguments = parser().parse_args(
        [
            "train",
            "--manifest",
            "unused",
            "--output",
            "unused",
            "--global-image-size",
            "512",
            "--initialize-global-detail",
        ]
    )

    assert arguments.global_image_size == 512
    assert arguments.initialize_global_detail
    assert not TrainingConfig().initialize_global_detail


def test_global_detail_checkpoint_preserves_opt_in_graph_and_original_defaults(
    tmp_path,
):
    source, target = configurations()
    model = TinyGridDetector(target).eval()
    path = tmp_path / "detail.pt"
    save_checkpoint(path, model, {"purpose": "functional contract"})
    recovered, _ = load_checkpoint(path)
    image = torch.rand(1, 3, 120, 120)

    for actual, expected in zip(recovered(image), model(image), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    assert recovered.config.global_image_size == 64
    assert TinyGridDetector(source).detail_stem is None


def test_global_detail_retains_budget_and_reduces_macs_against_full_deep_1200():
    source = DetectorConfig(architecture="pyramid", feature_channels=128)
    naive = TinyGridDetector(replace(source, image_size=1200))
    detailed = TinyGridDetector(replace(source, image_size=1200, global_image_size=512))
    naive_resources = model_resources(naive)
    resources = model_resources(detailed)

    assert resources["parameters"] < 1_000_000
    assert resources["global_image_size"] == 512
    assert resources["output_shapes"] == naive_resources["output_shapes"]
    assert resources["conv_linear_macs"] < naive_resources["conv_linear_macs"] / 2


def test_nonzero_detail_branch_exports_to_onnx_and_integer_only_tflite(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tensorflow")

    from oneshotscan.markers.export import (
        TFLiteRunner,
        export_onnx,
        export_tflite,
        validate_onnx,
    )

    source, target = configurations()
    model = TinyGridDetector(target).eval()
    initialize_global_detail(model, TinyGridDetector(source).eval())

    with torch.no_grad():
        model.detail_projection.weight.fill_(0.01)

    rng = np.random.default_rng(61)
    images = [rng.random((1, 120, 120, 3), dtype=np.float32) for _ in range(4)]
    onnx_path = tmp_path / "detail.onnx"
    export_onnx(model, onnx_path)
    parity = validate_onnx(model, onnx_path, images[:2])
    integer_path = tmp_path / "detail.tflite"
    report = export_tflite(model, integer_path, images)
    prediction = TFLiteRunner(integer_path)(images[0])

    assert max(parity["max_absolute_errors"].values()) < 2e-4
    assert report["graph_audit"]["float_tensor_count"] == 0
    assert report["graph_audit"]["integer_io"]
    assert prediction["heatmaps"].shape == (1, 4, 30, 30)


def test_global_detail_backward_on_cuda_remains_deterministic():
    if not torch.cuda.is_available():
        pytest.skip("CUDA runtime required")

    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        source, target = configurations()
        model = TinyGridDetector(target).cuda()
        initialize_global_detail(model, TinyGridDetector(source))
        output = model(torch.rand(1, 3, 120, 120, device="cuda"))
        sum(value.square().mean() for value in output).backward()

        assert torch.isfinite(model.detail_projection.weight.grad).all()
        assert model.detail_projection.weight.grad.abs().sum() > 0
    finally:
        torch.use_deterministic_algorithms(previous)

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oneshotscan.markers.losses import detector_loss, make_targets
from oneshotscan.markers.model import (
    DetectorConfig,
    TinyGridDetector,
    decode_torch,
    load_checkpoint,
    model_resources,
    save_checkpoint,
)


def pyramid_config(**kwargs):
    return DetectorConfig(
        rows=2,
        cols=2,
        image_size=64,
        feature_channels=8,
        context_dilations=(1, 2),
        architecture="pyramid",
        **kwargs,
    )


def test_pyramid_budget_retains_shared_subpixel_field():
    model = TinyGridDetector(DetectorConfig(architecture="pyramid"))
    resources = model_resources(model)

    assert resources["parameters"] < 1_000_000
    assert resources["head_stride"] == 4
    assert resources["output_shapes"] == [
        [1, 63, 128, 128],
        [1, 2, 128, 128],
        [1, 63],
        [1, 63, 4],
    ]
    assert resources["float32_output_bytes"] < 6 * 1024**2


def test_pyramid_shared_offsets_decode_exact_pixel_centers():
    config = pyramid_config()
    xy = torch.tensor([[[0.0, 0.0], [60.0, 1.0], [1.0, 60.0], [60.0, 60.0]]])
    target = make_targets(xy, torch.ones(1, 4, dtype=torch.bool), config)
    cells = config.head_size**2
    heatmap = torch.full((1, 4, cells), -20.0)
    heatmap.scatter_(-1, target["flat_index"].unsqueeze(-1), 20.0)
    offsets = torch.zeros(1, 2, cells)
    index = target["flat_index"][:, None].expand(-1, 2, -1)
    offsets.scatter_(-1, index, target["offset"].transpose(1, 2))
    decoded = decode_torch(
        (
            heatmap.reshape(1, 4, config.head_size, config.head_size),
            offsets.reshape(1, 2, config.head_size, config.head_size),
            torch.zeros(1, 4),
            torch.zeros(1, 4, 4),
        ),
        config,
    )

    torch.testing.assert_close(decoded["xy"], xy)


@pytest.mark.parametrize(
    "use_offsets,use_topology", [(True, True), (False, True), (True, False)]
)
def test_pyramid_local_confidence_and_losses_backpropagate(use_offsets, use_topology):
    config = pyramid_config(use_offsets=use_offsets, use_topology=use_topology)
    model = TinyGridDetector(config)
    xy = torch.tensor([[[12.0, 12.0], [48.0, 12.0], [12.0, 48.0], [48.0, 48.0]]])
    target = make_targets(xy, torch.ones(1, 4, dtype=torch.bool), config)
    output = model(torch.rand(1, 3, 64, 64))
    loss, components = detector_loss(output, target, config)
    loss.backward()

    assert torch.isfinite(loss)
    assert all(np.isfinite(value) for value in components.values())
    assert output[1].shape == (1, 2, 16, 16)
    assert model.confidence_head.weight.grad is not None
    assert torch.isfinite(model.confidence_head.weight.grad).all()
    assert model.pyramid_fusion.conv.weight.grad is not None


def test_pyramid_checkpoint_and_legacy_configuration_remain_compatible(tmp_path):
    model = TinyGridDetector(pyramid_config()).eval()
    image = torch.rand(1, 3, 64, 64)
    path = tmp_path / "pyramid.pt"
    save_checkpoint(path, model, {"kind": "numerical_contract"})
    recovered, _ = load_checkpoint(path)

    for actual, expected in zip(recovered(image), model(image), strict=True):
        torch.testing.assert_close(actual, expected)

    legacy = TinyGridDetector(
        DetectorConfig(image_size=64, feature_channels=8, context_dilations=(1,))
    ).eval()
    legacy_path = tmp_path / "legacy.pt"
    save_checkpoint(legacy_path, legacy, {})
    checkpoint = torch.load(legacy_path, weights_only=True)
    checkpoint["config"].pop("architecture")
    torch.save(checkpoint, legacy_path)
    loaded, _ = load_checkpoint(legacy_path)

    assert loaded.config.architecture == "legacy"
    assert loaded.config.head_stride == 8


def test_pyramid_onnx_and_integer_tflite_preserve_the_output_contract(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tensorflow")

    from oneshotscan.markers.export import (
        TFLiteRunner,
        export_onnx,
        export_tflite,
        validate_onnx,
    )

    model = TinyGridDetector(pyramid_config()).eval()
    rng = np.random.default_rng(4)
    calibration = [rng.random((1, 64, 64, 3), dtype=np.float32) for _ in range(6)]
    onnx_path = tmp_path / "pyramid.onnx"
    export_onnx(model, onnx_path)
    parity = validate_onnx(model, onnx_path, calibration[:2])
    tflite_path = tmp_path / "pyramid.int8.tflite"
    integer = export_tflite(model, tflite_path, calibration)
    output = TFLiteRunner(tflite_path)(calibration[0])

    assert max(parity["max_absolute_errors"].values()) < 2e-4
    assert integer["graph_audit"]["integer_io"]
    assert integer["graph_audit"]["float_tensor_count"] == 0
    assert output["heatmaps"].shape == (1, 4, 16, 16)
    assert output["offsets"].shape == (1, 2, 16, 16)
    assert output["confidence_logits"].shape == (1, 4)

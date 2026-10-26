from dataclasses import replace

import cv2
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


def config():
    return DetectorConfig(
        rows=2,
        cols=2,
        image_size=64,
        feature_channels=8,
        architecture="pyramid",
        context_dilations=(1, 2),
        anchor_guidance=True,
        confidence_output="probability",
    )


def test_spatial_anchor_budget_and_public_neighbor_layout():
    model = TinyGridDetector(
        DetectorConfig(
            architecture="pyramid", feature_channels=128, anchor_guidance=True
        )
    ).eval()
    resources = model_resources(model)

    assert resources["parameters"] < 1_000_000
    assert resources["output_shapes"][-1] == [1, 63, 6]

    small = TinyGridDetector(config()).eval()
    output = small(torch.rand(1, 3, 64, 64))
    prediction = decode_torch(output, small.config)

    assert prediction["neighbors_px"].shape == (1, 4, 4)
    assert prediction["anchors_px"].shape == (1, 4, 2)


def test_anchor_prior_has_bounded_range_and_the_expected_peak_location():
    model = TinyGridDetector(config()).eval()

    with torch.no_grad():
        model.heatmap_head.weight.zero_()
        model.heatmap_head.bias.zero_()
        model.anchor_head.weight.zero_()
        model.anchor_head.bias.fill_(0.25)

    output = model(torch.rand(1, 3, 64, 64))
    prediction = decode_torch(output, model.config)

    assert float(output[0].min()) >= -9.0
    assert float(output[0].max()) <= 0.0
    torch.testing.assert_close(prediction["xy"], torch.full((1, 4, 2), 17.5))
    torch.testing.assert_close(prediction["anchors_px"], torch.full((1, 4, 2), 16.0))


def test_anchor_supervision_reaches_spatial_head_and_backbone():
    model = TinyGridDetector(config())
    xy = torch.tensor([[[10.0, 10.0], [48.0, 10.0], [10.0, 48.0], [48.0, 48.0]]])
    targets = make_targets(xy, torch.ones(1, 4, dtype=torch.bool), model.config)
    loss, components = detector_loss(
        model(torch.rand(1, 3, 64, 64)), targets, model.config
    )
    loss.backward()

    assert components["global_anchor"] > 0
    assert model.anchor_head.weight.grad is not None
    assert torch.isfinite(model.anchor_head.weight.grad).all()
    assert torch.isfinite(model.fusion.conv.weight.grad).all()


def test_spatial_anchor_checkpoint_preserves_configuration_and_parameters(tmp_path):
    model = TinyGridDetector(config()).eval()
    path = tmp_path / "anchor.pt"
    save_checkpoint(path, model, {"kind": "functional_contract"})
    loaded, _ = load_checkpoint(path)
    image = torch.rand(1, 3, 64, 64)

    for first, second in zip(model(image), loaded(image), strict=True):
        torch.testing.assert_close(first, second)

    with pytest.raises(ValueError, match="pyramid"):
        replace(config(), architecture="legacy")


def test_anchor_exports_match_and_have_integer_only_auxiliary_outputs(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tensorflow")

    from oneshotscan.markers.export import (
        TFLiteRunner,
        export_onnx,
        export_tflite,
        validate_onnx,
    )

    model = TinyGridDetector(replace(config(), heatmap_floor=-12.0)).eval()
    rng = np.random.default_rng(4)
    images = [rng.random((1, 64, 64, 3), dtype=np.float32) for _ in range(4)]
    onnx_path = tmp_path / "anchor.onnx"
    export_onnx(model, onnx_path)
    validate_onnx(model, onnx_path, images[:2])
    integer_path = tmp_path / "anchor.tflite"
    report = export_tflite(model, integer_path, images)
    runner = TFLiteRunner(integer_path)
    output = runner(images[0])

    assert report["graph_audit"]["float_tensor_count"] == 0
    assert output["neighbors"].shape == (1, 4, 6)
    decoded = runner.predict(images[0][0], model.config)

    assert decoded["neighbors_px"].shape == (4, 2, 2)
    assert decoded["anchors_px"].shape == (4, 2)

    from oneshotscan.geometry.grid import resize_points

    stretched = cv2.resize(images[0][0], (192, 128))
    native = runner.predict(stretched, model.config)
    expected_anchors = resize_points(decoded["anchors_px"], (64, 64), (128, 192))

    np.testing.assert_allclose(native["anchors_px"], expected_anchors, atol=1e-5)


def test_spatial_anchor_pooling_matches_disjoint_adaptive_regions():
    model = TinyGridDetector(config()).eval()
    features = []
    pooled = []
    feature_hook = model.fusion.register_forward_hook(
        lambda module, inputs, output: features.append(output.detach())
    )
    anchor_hook = model.anchor_head.register_forward_pre_hook(
        lambda module, inputs: pooled.append(inputs[0].detach())
    )

    with torch.no_grad():
        model(torch.rand(1, 3, 64, 64))

    feature_hook.remove()
    anchor_hook.remove()
    expected = torch.nn.functional.adaptive_avg_pool2d(features[0], (4, 4))

    torch.testing.assert_close(pooled[0], expected.flatten(1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_spatial_anchor_backward_preserves_deterministic_cuda_execution():
    previous = torch.are_deterministic_algorithms_enabled()

    try:
        torch.use_deterministic_algorithms(True)
        model = TinyGridDetector(config()).cuda()
        xy = torch.tensor(
            [[[10.0, 10.0], [48.0, 10.0], [10.0, 48.0], [48.0, 48.0]]],
            device="cuda",
        )
        visible = torch.ones(1, 4, dtype=torch.bool, device="cuda")
        targets = make_targets(xy, visible, model.config)
        output = model(torch.rand(1, 3, 64, 64, device="cuda"))
        loss, _ = detector_loss(output, targets, model.config)
        loss.backward()

        assert model.anchor_head.weight.grad is not None
        assert torch.isfinite(model.anchor_head.weight.grad).all()
        assert torch.are_deterministic_algorithms_enabled()
    finally:
        torch.use_deterministic_algorithms(previous)

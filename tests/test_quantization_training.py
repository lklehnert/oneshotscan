from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oneshotscan.markers.losses import detector_loss, make_targets
from oneshotscan.markers.model import DetectorConfig, TinyGridDetector, decode_torch
from oneshotscan.markers.quantization import (
    configure_fake_quantization,
    fake_quantize_weight,
)
from oneshotscan.markers.train import TrainingConfig


def config():
    return DetectorConfig(
        rows=2,
        cols=2,
        image_size=64,
        feature_channels=8,
        architecture="pyramid",
        context_dilations=(1, 2),
    )


def test_probability_confidence_encoding_preserves_decoded_values():
    logits_model = TinyGridDetector(config()).eval()
    probability_model = TinyGridDetector(
        replace(config(), confidence_output="probability")
    ).eval()
    probability_model.load_state_dict(logits_model.state_dict())
    image = torch.rand(1, 3, 64, 64)
    logits = decode_torch(logits_model(image), logits_model.config)
    probability = decode_torch(probability_model(image), probability_model.config)

    for name in logits:
        torch.testing.assert_close(probability[name], logits[name])


def test_folded_fake_quantization_backpropagates_without_updating_batch_statistics():
    model = TinyGridDetector(replace(config(), confidence_output="probability"))
    configure_fake_quantization(model, True)
    previous_mean = model.stem.norm.running_mean.clone()
    xy = torch.tensor([[[10.0, 10.0], [48.0, 10.0], [10.0, 48.0], [48.0, 48.0]]])
    target = make_targets(xy, torch.ones(1, 4, dtype=torch.bool), model.config)
    output = model(torch.rand(1, 3, 64, 64))
    loss, components = detector_loss(
        output, target, model.config, peak_margin_weight=0.2
    )
    loss.backward()

    torch.testing.assert_close(model.stem.norm.running_mean, previous_mean)
    assert all(np.isfinite(value) for value in components.values())
    assert components["peak_margin"] > 0
    assert model.stem.conv.weight.grad is not None
    assert torch.isfinite(model.stem.conv.weight.grad).all()
    assert torch.isfinite(model.heatmap_head.weight.grad).all()


def test_training_quantization_flags_do_not_change_eval_or_checkpoint_parameters():
    model = TinyGridDetector(config()).eval()
    state = {name: value.clone() for name, value in model.state_dict().items()}
    image = torch.rand(1, 3, 64, 64)
    expected = model(image)
    configure_fake_quantization(model, True)
    actual = model(image)

    for first, second in zip(actual, expected, strict=True):
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)


def test_fake_quantized_weight_keeps_independent_output_channel_scales():
    weight = torch.tensor([[0.001, 0.002], [10.0, 20.0]], requires_grad=True)
    quantized = fake_quantize_weight(weight)
    quantized.sum().backward()

    assert abs(float(quantized[0, 0]) - 0.001) < 1e-5
    assert abs(float(quantized[1, 0]) - 10.0) < 0.1
    assert torch.isfinite(weight.grad).all()


def test_fake_quantization_requires_an_initializer_and_valid_margin_weight():
    with pytest.raises(ValueError, match="initial checkpoint"):
        TrainingConfig(quantization_aware=True)

    with pytest.raises(ValueError, match="nonnegative"):
        TrainingConfig(peak_margin_weight=-1)

    with pytest.raises(ValueError, match="Confidence output"):
        replace(config(), confidence_output="unknown")


def test_probability_confidence_exports_with_integer_probability_range(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tensorflow")

    from oneshotscan.markers.export import (
        TFLiteRunner,
        export_onnx,
        export_tflite,
        validate_onnx,
    )

    model = TinyGridDetector(
        replace(config(), confidence_output="probability", heatmap_floor=-12.0)
    ).eval()
    rng = np.random.default_rng(8)
    images = [rng.random((1, 64, 64, 3), dtype=np.float32) for _ in range(4)]
    onnx_path = tmp_path / "probability.onnx"
    export_onnx(model, onnx_path)
    validate_onnx(model, onnx_path, images[:2])
    integer_path = tmp_path / "probability.tflite"
    report = export_tflite(model, integer_path, images)
    runner = TFLiteRunner(integer_path)
    scale, zero = runner.output_details["confidence_logits"]["quantization"]

    assert report["graph_audit"]["float_tensor_count"] == 0
    assert scale == pytest.approx(1 / 256)
    assert zero == -128
    assert np.all((runner(images[0])["confidence_logits"] >= 0))
    assert np.all((runner(images[0])["confidence_logits"] <= 1))


def test_representative_selection_spans_training_sessions_instead_of_a_prefix():
    from oneshotscan.markers.export import representative_indices

    selected = representative_indices(774, 128)

    assert len(selected) == 128
    assert selected[0] == 0
    assert selected[-1] == 773
    assert len(np.unique(selected)) == len(selected)
    np.testing.assert_array_equal(representative_indices(3, 128), [0, 1, 2])

    with pytest.raises(ValueError, match="positive"):
        representative_indices(0, 128)


def test_heatmap_background_floor_preserves_resolved_peak_coordinates():
    plain = TinyGridDetector(config()).eval()
    floored = TinyGridDetector(replace(config(), heatmap_floor=-12.0)).eval()
    floored.load_state_dict(plain.state_dict())
    image = torch.rand(1, 3, 64, 64)
    first = plain(image)
    second = floored(image)

    assert float(second[0].min()) >= -12.0
    assert torch.all(first[0].flatten(2).max(dim=-1).values > -12.0)
    torch.testing.assert_close(
        decode_torch(first, plain.config)["xy"],
        decode_torch(second, floored.config)["xy"],
    )

    with pytest.raises(ValueError, match="negative"):
        replace(config(), heatmap_floor=1.0)


def test_representative_occlusion_is_deterministic_bounded_and_keeps_source_unchanged():
    from oneshotscan.markers.export import occluded_representative

    image = np.ones((1, 64, 64, 3), dtype=np.float32)
    first = occluded_representative(image, np.random.default_rng(2026))
    second = occluded_representative(image, np.random.default_rng(2026))

    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(image, np.ones_like(image))
    assert first.shape == image.shape
    assert first.dtype == np.float32
    assert np.isfinite(first).all()
    assert 0 <= first.min() <= first.max() <= 1
    assert 0.3 < (first[..., 0] < 0.1).mean() < 0.95

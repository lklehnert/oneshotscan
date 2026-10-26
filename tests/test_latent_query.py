from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from oneshotscan.geometry.latent_query import (
    DualEncoderQueryNet,
    QueryConfig,
    load_query_checkpoint,
    material_queries,
    save_query_checkpoint,
)
from oneshotscan.geometry.latent_query_training import (
    curvature_weights,
    query_training_loss,
    sample_material_field,
    sample_queries,
)


@pytest.fixture(params=("depthwise", "residual"))
def image_backbone(request):
    return request.param


def small_config():
    return QueryConfig(
        input_size=128,
        boundary_latent=8,
        image_latent=32,
        hidden=16,
        fourier_bands=2,
        grid_rows=9,
        grid_cols=7,
    )


def test_continuous_label_sampling_includes_all_edges_and_affine_fields():
    uv = torch.cat((material_queries((9, 7)), torch.tensor([[[0.317, 0.629]]])), dim=1)
    field_uv = material_queries((9, 7)).reshape(1, 9, 7, 2).permute(0, 3, 1, 2)
    field = torch.cat((2 * field_uv + 0.1, field_uv[:, :1] - field_uv[:, 1:]), dim=1)
    actual = sample_material_field(field, uv)
    expected = torch.cat((2 * uv + 0.1, uv[..., :1] - uv[..., 1:]), dim=-1)

    torch.testing.assert_close(actual, expected, atol=3e-7, rtol=1e-6)
    torch.testing.assert_close(actual[0, 0, :2], torch.tensor([0.1, 0.1]))
    torch.testing.assert_close(actual[0, -2, :2], torch.tensor([2.1, 2.1]))

    with pytest.raises(ValueError, match="inside"):
        sample_material_field(field, uv + 2)

    with pytest.raises(ValueError, match="BCHW"):
        sample_material_field(field[0], uv)


@pytest.mark.parametrize("local_context", [False, True])
def test_chunked_queries_encode_each_input_once_and_match_dense_decoding(
    local_context, image_backbone
):
    torch.manual_seed(41)
    model = DualEncoderQueryNet(
        replace(
            small_config(), local_context=local_context, image_backbone=image_backbone
        )
    ).eval()
    image = torch.rand(2, 4, 128, 128)
    queries = material_queries(model.config.grid_hw)
    calls = []
    handle = model.image_encoder.register_forward_hook(lambda *args: calls.append(1))

    with torch.no_grad():
        chunked = model.query_chunks(image, queries, chunk_size=11)

    handle.remove()

    with torch.no_grad():
        direct = model(image, queries)
        regular = model(image)

    assert len(calls) == 1

    for first, second in zip(chunked, direct, strict=True):
        torch.testing.assert_close(first, second, atol=3e-7, rtol=1e-5)

    for field, points in zip(regular, direct, strict=True):
        expected = points.transpose(1, 2).reshape(2, -1, 9, 7)
        torch.testing.assert_close(field, expected, rtol=0, atol=0)

    with pytest.raises(ValueError, match="positive integer"):
        model.query_chunks(image, queries, chunk_size=0)


@pytest.mark.parametrize("local_context", [False, True])
def test_image_encoder_ignores_pixels_outside_boundary(local_context, image_backbone):
    model = DualEncoderQueryNet(
        replace(
            small_config(), local_context=local_context, image_backbone=image_backbone
        )
    ).eval()
    image = torch.rand(1, 4, 128, 128)
    image[:, 3] = 0
    image[:, 3, 20:100, 20:100] = 1
    changed = image.clone()
    outside = ~image[:, 3:4].bool()
    changed[:, :3] = torch.where(outside, 1 - image[:, :3], image[:, :3])

    with torch.no_grad():
        torch.testing.assert_close(
            model.encode(image), model.encode(changed), rtol=0, atol=0
        )


def backward(device, local_context=False, image_backbone="depthwise"):
    torch.manual_seed(131)
    model = DualEncoderQueryNet(
        replace(
            small_config(), local_context=local_context, image_backbone=image_backbone
        )
    ).to(device)
    image = torch.rand(2, 4, 128, 128, device=device)
    targets = material_queries((9, 7), device=device).reshape(1, 9, 7, 2)
    targets = targets.permute(0, 3, 1, 2).repeat(2, 1, 1, 1) + 0.025
    shape = torch.full((2, 3, 9, 7), 0.1, device=device)
    uv = torch.rand(2, 19, 2, device=device)
    loss, values = query_training_loss(model, image, targets, shape, uv)
    loss.backward()

    assert torch.isfinite(loss)
    assert all(value >= 0 for value in values.values())

    components = [model.boundary_encoder, model.image_encoder, model.decoder]

    if local_context:
        components += [model.local_projection, model.local_condition]

    for component in components:
        gradients = [parameter.grad for parameter in component.parameters()]
        assert all(
            value is not None and torch.isfinite(value).all() for value in gradients
        )
        assert sum(float(value.abs().sum()) for value in gradients) > 0


@pytest.mark.parametrize("local_context", [False, True])
def test_geometry_loss_trains_both_encoders_and_coordinate_decoder(
    local_context, image_backbone
):
    backward("cpu", local_context, image_backbone)


@pytest.mark.parametrize("local_context", [False, True])
def test_cuda_backward_uses_deterministic_operations(local_context, image_backbone):
    if not torch.cuda.is_available():
        pytest.skip("CUDA runtime required")

    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        backward("cuda", local_context, image_backbone)
    finally:
        torch.use_deterministic_algorithms(previous)


def test_sampling_is_reproducible_and_uniform_coverage_is_retained():
    uv = material_queries((9, 7)).reshape(1, 9, 7, 2).permute(0, 3, 1, 2)
    folded = uv.clone()
    folded[:, 0] += 0.15 * (uv[:, 1] - 0.5).abs()
    weights = curvature_weights(folded).reshape(9, 7)

    assert weights[4].mean() > weights[1].mean()

    def queries(fraction):
        return sample_queries(
            folded,
            1000,
            importance_fraction=fraction,
            generator=torch.Generator().manual_seed(23),
        )

    first, repeated, uniform = queries(0.5), queries(0.5), queries(0)
    torch.testing.assert_close(first, repeated, rtol=0, atol=0)
    torch.testing.assert_close(first[:, :500], uniform[:, :500], rtol=0, atol=0)
    assert ((first >= 0) & (first <= 1)).all()
    assert ((first[:, 500:, 1] - 0.5).abs() < 0.1).float().mean() > 0.9

    with pytest.raises(ValueError, match="importance"):
        queries(1)


def test_checkpoints_record_explicit_query_configuration(tmp_path):
    model = DualEncoderQueryNet(small_config()).eval()
    path = tmp_path / "query.pt"
    save_query_checkpoint(path, model, {"purpose": "numerical contract; no training"})
    recovered, metadata = load_query_checkpoint(path)
    image = torch.rand(1, 4, 128, 128)

    assert recovered.config == model.config
    assert metadata["purpose"] == "numerical contract; no training"
    assert not path.with_suffix(".pt.tmp").exists()

    with torch.no_grad():
        for first, second in zip(model(image), recovered(image), strict=True):
            torch.testing.assert_close(first, second, rtol=0, atol=0)

    with pytest.raises(ValueError, match="positive integers"):
        replace(model.config, boundary_latent=True)


@pytest.mark.parametrize("local_context", [False, True])
def test_batched_uv_decoder_onnx_preserves_predictions(
    tmp_path, local_context, image_backbone
):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    from oneshotscan.deployment.runtime import StageInputs, export_stage

    model = DualEncoderQueryNet(
        replace(
            small_config(), local_context=local_context, image_backbone=image_backbone
        )
    ).eval()
    stage = StageInputs(
        "dual-encoder-query",
        model,
        (torch.rand(1, 4, 128, 128), torch.rand(1, 23, 2)),
        ("page_rgb_mask", "material_queries"),
        ("xy", "shape"),
    )
    report = export_stage(stage, tmp_path / "query.onnx")

    assert report["parity"]["result"] == "pass"
    assert report["parity"]["atol"] == 2e-4


def test_query_predictor_preserves_native_photo_coordinates(tmp_path):
    import numpy as np

    from oneshotscan.geometry.latent_query import QueryGridPredictor

    model = DualEncoderQueryNet(small_config()).eval()

    with torch.no_grad():
        model.decoder[-1].weight.zero_()
        model.decoder[-1].bias.zero_()

    path = tmp_path / "query.pt"
    save_query_checkpoint(path, model, {"training_sources": ["uvdoc-raw"]})
    photo = np.full((201, 151, 3), 0.7, dtype=np.float32)
    mask = np.zeros(photo.shape[:2], dtype=bool)
    mask[20:181, 20:131] = True
    boundary = {
        "mask": mask,
        "corners_xy": np.array([[20, 20], [130, 20], [130, 180], [20, 180]]),
    }
    prediction = QueryGridPredictor(path).predict(photo, boundary, 110 / 160)
    expected = material_queries((9, 7)).numpy().reshape(9, 7, 2)
    expected = expected * [110, 160] + [20, 20]

    np.testing.assert_allclose(prediction["xy"], expected, atol=1e-5)
    assert prediction["shape_canonical"].shape == (9, 7, 3)
    assert prediction["inference_inputs"] == [
        "ordinary RGB",
        "predicted RGB page boundary",
    ]


def test_experimental_backend_is_an_installation_choice(monkeypatch, tmp_path):
    import inspect
    import oneshotscan.lighting.conditioned_illumination as lighting_module
    import oneshotscan.pipeline.scanner as scanner_module

    calls = []

    class Geometry:
        def __init__(self, assets, *, device, grid_backend):
            calls.append((device, grid_backend))

    class Lighting:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(scanner_module, "require_assets", lambda assets: None)
    monkeypatch.setattr(scanner_module, "GeometryScanner", Geometry)
    monkeypatch.setattr(lighting_module, "LightingStages", Lighting)
    assets = scanner_module.ScanModelAssets.from_directory(tmp_path)
    scanner_module.PhotoScanner(assets, grid_backend="query")
    scanner_module.PhotoScanner(assets)

    assert calls == [("cpu", "query"), ("cpu", "compact")]
    assert list(inspect.signature(scanner_module.PhotoScanner.scan).parameters) == [
        "self",
        "photo",
        "intrinsics",
    ]


@pytest.mark.parametrize("local_context", [False, True])
def test_queries_reject_nonfinite_and_outside_material_coordinates(
    local_context, image_backbone
):
    model = DualEncoderQueryNet(
        replace(
            small_config(), local_context=local_context, image_backbone=image_backbone
        )
    ).eval()
    image = torch.rand(1, 4, 128, 128)

    for value in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="inside"):
            model(image, torch.tensor([[[value, 0.5]]]))


def test_residual_backbone_checkpoint_preserves_configuration(tmp_path):
    config = replace(small_config(), local_context=True, image_backbone="residual")
    model = DualEncoderQueryNet(config).eval()
    path = tmp_path / "residual.pt"
    save_query_checkpoint(path, model, {"training_sources": ["uvdoc-raw", "doc3d"]})
    loaded, metadata = load_query_checkpoint(path)
    image = torch.rand(1, 4, 128, 128)
    uv = torch.rand(1, 13, 2)

    with torch.inference_mode():
        torch.testing.assert_close(loaded(image, uv), model(image, uv))

    assert loaded.config == config
    assert metadata["training_sources"] == ["uvdoc-raw", "doc3d"]

    with pytest.raises(ValueError, match="Image backbone"):
        replace(config, image_backbone="unsupported")

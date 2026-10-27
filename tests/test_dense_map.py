import numpy as np
import pytest
import torch

from oneshotscan.geometry.dense_map import (
    DenseBackwardUNet,
    DenseMapConfig,
    load_dense_checkpoint,
    save_dense_checkpoint,
)
from oneshotscan.geometry.foreground import isolate_foreground
from oneshotscan.geometry.map_inference import DenseGridPredictor
from oneshotscan.geometry.map_training import (
    create_geometry_model,
    initialize_geometry,
    save_geometry_checkpoint,
)


def small_model():
    return DenseBackwardUNet(
        DenseMapConfig(input_size=128, grid_rows=13, grid_cols=9, base_channels=16)
    )


def activate_predictions(model):
    torch.nn.init.normal_(model.field.weight, std=0.003)


def test_zero_head_retains_full_material_domain_without_generating_rgb():
    model = small_model().eval()
    image = torch.rand(2, 3, 128, 128)
    mask = torch.ones(2, 1, 128, 128)

    with torch.no_grad():
        xy, shape = model(image, mask)
        stages = model.training_predictions(image, mask)

    assert xy.shape == (2, 2, 13, 9)
    assert shape.shape == (2, 3, 13, 9)
    torch.testing.assert_close(xy, model.material.expand_as(xy), rtol=0, atol=0)
    torch.testing.assert_close(shape, torch.zeros_like(shape), rtol=0, atol=0)
    assert len(stages) == 1
    torch.testing.assert_close(stages[0], torch.cat((xy, shape), dim=1))
    description = model.describe_mapping()
    assert description["spatial_skip_connections_used"]
    assert not description["coordinate_query_model_used"]
    assert not description["coordinate_positional_encoding_used"]
    assert not description["global_image_vector_used"]


def test_mask_blocks_background_and_nonzero_head_uses_foreground_details():
    torch.manual_seed(712)
    model = small_model().eval()
    activate_predictions(model)
    image = torch.rand(1, 3, 128, 128)
    mask = torch.zeros(1, 1, 128, 128)
    mask[..., 13:116, 19:110] = 1
    background_changed = image * mask + (1 - mask) * torch.rand_like(image)
    foreground_changed = image * (1 - mask) + mask * torch.rand_like(image)

    with torch.no_grad():
        first = model.predict_field(image, mask)
        same = model.predict_field(background_changed, mask)
        different = model.predict_field(foreground_changed, mask)

    torch.testing.assert_close(first, same, rtol=0, atol=0)
    assert (first - different).abs().max() > 1e-4
    assert (first[:, :2] - model.material).abs().max() <= 0.5
    assert first[:, 2:].abs().max() <= 1


def test_nonzero_gradients_reach_spatial_encoder_context_decoder_and_input():
    model = small_model().train()
    activate_predictions(model)
    image = torch.rand(2, 3, 128, 128, requires_grad=True)
    mask = torch.ones(2, 1, 128, 128)
    prediction = model.predict_field(image, mask)
    prediction.square().mean().backward()

    for module in (
        model.stem,
        model.downsample,
        model.context,
        model.decode,
        model.field,
    ):
        gradients = [p.grad for p in module.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in gradients)
        assert all(g.abs().sum() > 0 for g in gradients)

    assert torch.isfinite(image.grad).all()
    assert image.grad.abs().sum() > 0


def test_checkpoint_roundtrip_initialization_and_shared_factory(tmp_path):
    model = small_model().eval()
    activate_predictions(model)
    path = tmp_path / "direct.pt"
    metadata = {"training_sources": ["doc3d", "uvdoc-raw"], "experiment": "fixture"}
    save_geometry_checkpoint(path, model, metadata)
    restored, restored_metadata = load_dense_checkpoint(path)
    initialized = small_model()
    initialize_geometry(initialized, path)
    assert restored.config == model.config
    assert restored_metadata == metadata

    for name, expected in model.state_dict().items():
        torch.testing.assert_close(
            restored.state_dict()[name], expected, rtol=0, atol=0
        )
        torch.testing.assert_close(
            initialized.state_dict()[name], expected, rtol=0, atol=0
        )

    configured = create_geometry_model("unet", input_size=128, dense_channels=24)
    assert configured.config.base_channels == 24

    with pytest.raises(ValueError, match="matching configuration"):
        initialize_geometry(configured, path)

    with pytest.raises(ValueError, match="Recurrent-only"):
        create_geometry_model("unet", neighborhood_radius=2)

    with pytest.raises(ValueError, match="Unknown sampling-map"):
        create_geometry_model("unknown")


def test_predictor_restores_native_source_coordinates_and_boundary(tmp_path):
    path = tmp_path / "direct.pt"
    save_dense_checkpoint(path, small_model().eval(), {"training_sources": ["doc3d"]})
    predictor = DenseGridPredictor(path)
    photo = np.full((260, 380, 3), 0.7, dtype=np.float32)
    mask = np.zeros(photo.shape[:2], dtype=bool)
    mask[20:240, 32:350] = True
    boundary = {"mask": mask}
    prepared = isolate_foreground(photo, boundary, input_size=128)
    prediction = predictor.predict(photo, boundary, aspect=1.2)
    unit = predictor.model.material[0].permute(1, 2, 0).numpy()
    transform = prepared.unit_to_photo
    expected = unit @ transform[:2, :2].T + transform[:2, 2]
    np.testing.assert_allclose(prediction["xy"], expected, atol=2e-5, rtol=0)
    assert not prediction["diagnostics"]["learned_rgb_output"]
    assert (
        prediction["diagnostics"]["mapping_direction"] == "paper UV to source-photo XY"
    )
    assert prediction["diagnostics"]["grid_hw"] == [13, 9]


@pytest.mark.parametrize(
    "settings",
    [
        {"input_size": 64},
        {"input_size": 130},
        {"grid_rows": True},
        {"grid_cols": 2},
        {"base_channels": 17},
        {"maximum_displacement": 0},
        {"maximum_displacement": float("nan")},
    ],
)
def test_invalid_direct_map_configuration_is_rejected(settings):
    with pytest.raises(ValueError, match="Invalid direct"):
        DenseMapConfig(**settings)


def test_invalid_input_shape_is_rejected():
    with pytest.raises(ValueError, match="configured RGB"):
        small_model()(torch.zeros(1, 3, 64, 64), torch.ones(1, 1, 64, 64))


def test_nonzero_direct_map_onnx_matches_native_output(tmp_path):
    onnx = pytest.importorskip("onnx")
    runtime = pytest.importorskip("onnxruntime")
    model = small_model().eval()
    activate_predictions(model)
    image = torch.rand(1, 3, 128, 128)
    mask = torch.ones(1, 1, 128, 128)
    path = tmp_path / "mapping.onnx"
    torch.onnx.export(
        model,
        (image, mask),
        str(path),
        opset_version=17,
        input_names=["rgb", "mask"],
        output_names=["source_xy", "relative_xyz"],
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(path))
    session = runtime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    exported = session.run(None, {"rgb": image.numpy(), "mask": mask.numpy()})

    with torch.no_grad():
        expected = model(image, mask)

    for actual, target in zip(exported, expected):
        np.testing.assert_allclose(actual, target.numpy(), atol=3e-6, rtol=3e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_direct_map_cuda_gradients_are_finite_and_deterministic():
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        model = small_model().cuda().train()
        activate_predictions(model)
        image = torch.rand(2, 3, 128, 128, device="cuda")
        mask = torch.ones(2, 1, 128, 128, device="cuda")
        results = []

        for _ in range(2):
            model.zero_grad(set_to_none=True)
            model.predict_field(image, mask).square().mean().backward()
            results.append([p.grad.detach().clone() for p in model.parameters()])

        for first, second in zip(*results):
            assert torch.isfinite(first).all()
            torch.testing.assert_close(first, second, rtol=0, atol=0)
    finally:
        torch.use_deterministic_algorithms(previous)

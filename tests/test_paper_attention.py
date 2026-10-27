import numpy as np
import pytest
import torch
from torch.nn import functional as F

from oneshotscan.geometry.dense_map import load_dense_checkpoint
from oneshotscan.geometry.foreground import isolate_foreground
from oneshotscan.geometry.map_inference import DenseGridPredictor
from oneshotscan.geometry.map_training import (
    create_geometry_model,
    initialize_geometry,
    mapping_loss,
    save_geometry_checkpoint,
)
from oneshotscan.geometry.paper_attention import (
    AlignedPaperRefinement,
    PaperAttentionConfig,
    PaperAttentionMap,
    PaperCrossAttention,
    sample_image_features,
    unit_coordinates,
)


def small_model(**settings):
    return PaperAttentionMap(
        PaperAttentionConfig(
            input_size=128,
            grid_rows=13,
            grid_cols=9,
            base_channels=16,
            attention_layers=1,
            **settings,
        )
    )


def activate_predictions(model):
    torch.nn.init.normal_(model.coarse_head.weight, std=0.003)

    for stage in model.refine:
        torch.nn.init.normal_(stage.update.weight, std=0.003)


def test_zero_updates_preserve_the_entire_material_domain_at_every_stage():
    model = small_model().eval()
    image = torch.rand(2, 3, 128, 128)
    mask = torch.ones(2, 1, 128, 128)

    with torch.no_grad():
        stages = model.training_predictions(image, mask)
        coordinates, shape = model(image, mask)

    assert len(stages) == 4
    assert coordinates.shape == (2, 2, 13, 9)
    assert shape.shape == (2, 3, 13, 9)

    for stage in stages:
        torch.testing.assert_close(
            stage[:, :2], model.material.expand_as(stage[:, :2]), atol=3e-7, rtol=0
        )
        torch.testing.assert_close(
            stage[:, 2:], torch.zeros_like(shape), atol=0, rtol=0
        )

    description = model.describe_mapping()
    assert description["coordinate_query_model_used"]
    assert description["spatial_skip_connections_used"]
    assert not description["global_image_vector_used"]
    assert description["refinement_iterations"] == 3


@pytest.mark.parametrize("positions", ["none", "xy"])
def test_foreground_changes_predictions_and_background_is_ignored(positions):
    torch.manual_seed(863)
    model = small_model(attention_position=positions).eval()
    activate_predictions(model)
    image = torch.rand(1, 3, 128, 128)
    mask = torch.zeros(1, 1, 128, 128)
    mask[..., 12:117, 18:111] = 1
    changed_background = image * mask + torch.rand_like(image) * (1 - mask)
    changed_foreground = image * (1 - mask) + torch.rand_like(image) * mask

    with torch.no_grad():
        baseline = model(image, mask)
        same = model(changed_background, mask)
        different = model(changed_foreground, mask)

    for first, second in zip(baseline, same):
        torch.testing.assert_close(first, second, atol=0, rtol=0)

    assert (baseline[0] - different[0]).abs().max() > 1e-4


def test_cross_attention_reads_remote_memory_and_backpropagates_to_every_token():
    torch.manual_seed(877)
    layer = PaperCrossAttention(16)
    tokens = torch.rand(2, 6, 16, requires_grad=True)
    memory = torch.rand(2, 15, 16, requires_grad=True)
    paper_position = torch.rand(1, 6, 16)
    image_position = torch.rand(1, 15, 16)
    changed = memory.detach().clone()
    changed[:, -1, 0] += 2
    first = layer(tokens, memory, paper_position, image_position)
    second = layer(tokens, changed, paper_position, image_position)
    assert (first[:, 0] - second[:, 0]).abs().max() > 1e-4
    first.square().mean().backward()
    assert torch.isfinite(tokens.grad).all()
    assert torch.isfinite(memory.grad).all()
    assert (memory.grad.abs().sum(-1) > 0).all()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in layer.parameters()
    )


def test_aligned_feature_lookup_matches_bilinear_sampling_and_coordinate_gradients():
    torch.manual_seed(881)
    features = torch.rand(2, 3, 7, 9, requires_grad=True)
    locations = torch.rand(2, 2, 4, 5, requires_grad=True)
    sampled = sample_image_features(features, locations)
    expected = F.grid_sample(
        features,
        locations.permute(0, 2, 3, 1) * 2 - 1,
        align_corners=True,
        padding_mode="border",
    )
    torch.testing.assert_close(sampled, expected, atol=5e-7, rtol=1e-6)
    sampled.square().mean().backward()
    feature_gradient = features.grad.clone()
    location_gradient = locations.grad.clone()
    features.grad = None
    locations.grad = None
    expected.square().mean().backward()
    torch.testing.assert_close(features.grad, feature_gradient, atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(locations.grad, location_gradient, atol=1e-7, rtol=1e-5)
    assert location_gradient.abs().sum() > 0


def test_feature_border_clamp_does_not_hide_out_of_domain_geometry():
    refinement = AlignedPaperRefinement(16, 8, 8, 8, 0.1).eval()
    geometry = torch.zeros(1, 5, 4, 4)
    geometry[:, 0] = -0.25
    geometry[:, 1] = 1.25
    original = geometry.clone()

    with torch.no_grad():
        _, output = refinement(
            torch.rand(1, 16, 4, 4), geometry, torch.rand(1, 8, 8, 8)
        )

    torch.testing.assert_close(geometry, original, atol=0, rtol=0)
    torch.testing.assert_close(output[:, 0], torch.full((1, 8, 8), -0.25))
    torch.testing.assert_close(output[:, 1], torch.full((1, 8, 8), 1.25))
    assert output[:, 0].max() < 0
    assert output[:, 1].min() > 1


def test_shared_loss_reaches_every_encoder_attention_and_refinement_parameter():
    torch.manual_seed(883)
    model = small_model().train()
    activate_predictions(model)
    image = torch.rand(1, 3, 128, 128, requires_grad=True)
    mask = torch.ones(1, 1, 128, 128)
    material = unit_coordinates(13, 9)
    shape = torch.cat((material - 0.5, torch.zeros_like(material[:, :1])), dim=1)
    batch = {
        "canonical_xy": (material * 127).permute(0, 2, 3, 1),
        "canonical_xyz": shape.permute(0, 2, 3, 1),
        "unit_to_photo": torch.tensor([[[127.0, 0, 0], [0, 127, 0], [0, 0, 1]]]),
        "photo_hw": torch.tensor([[128, 128]]),
    }
    loss, parts = mapping_loss(
        model.training_predictions(image, mask), batch, topology_weight=0.5
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert "orientation_violation" in parts

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name

    assert torch.isfinite(image.grad).all()
    assert image.grad.abs().sum() > 0


def test_factory_checkpoint_initialization_and_native_coordinate_restoration(tmp_path):
    torch.manual_seed(887)
    model = small_model().eval()
    activate_predictions(model)
    checkpoint = tmp_path / "paper.pt"
    metadata = {"training_sources": ["doc3d", "uvdoc-raw"]}
    save_geometry_checkpoint(checkpoint, model, metadata)
    restored, loaded_metadata = load_dense_checkpoint(checkpoint)
    initialized = small_model()
    initialize_geometry(initialized, checkpoint)
    assert type(restored) is PaperAttentionMap
    assert restored.config == model.config
    assert loaded_metadata == metadata

    for name, expected in model.state_dict().items():
        torch.testing.assert_close(
            restored.state_dict()[name], expected, atol=0, rtol=0
        )
        torch.testing.assert_close(
            initialized.state_dict()[name], expected, atol=0, rtol=0
        )

    configured = create_geometry_model(
        "paper-attention",
        input_size=128,
        dense_channels=16,
        attention_layers=2,
        attention_position="xy",
        coordinate_channels=True,
    )
    assert type(configured) is PaperAttentionMap
    assert configured.config.attention_layers == 2

    with pytest.raises(ValueError, match="matching configuration"):
        initialize_geometry(configured, checkpoint)

    photo = np.full((260, 380, 3), 0.7, dtype=np.float32)
    mask = np.zeros(photo.shape[:2], dtype=bool)
    mask[20:240, 32:350] = True
    boundary = {"mask": mask}
    prepared = isolate_foreground(photo, boundary, input_size=128)
    image = torch.from_numpy(prepared.rgb.transpose(2, 0, 1).copy())[None]
    model_mask = torch.from_numpy(prepared.mask.astype(np.float32))[None, None]

    with torch.no_grad():
        unit_xy, _ = restored(image, model_mask)

    transform = prepared.unit_to_photo
    expected = unit_xy[0].permute(1, 2, 0).numpy() @ transform[:2, :2].T
    expected += transform[:2, 2]
    prediction = DenseGridPredictor(checkpoint).predict(photo, boundary, 1.2)
    np.testing.assert_allclose(prediction["xy"], expected, atol=3e-5, rtol=0)
    assert not prediction["diagnostics"]["learned_rgb_output"]
    assert prediction["diagnostics"]["coordinate_query_model_used"]
    assert prediction["diagnostics"]["grid_hw"] == [13, 9]


@pytest.mark.parametrize(
    "settings",
    [
        {"attention_layers": 0, "attention_position": "none"},
        {"refinement_levels": 0},
        {"refinement_levels": True},
        {"refinement_levels": 5},
    ],
)
def test_invalid_paper_decoder_configuration_is_rejected(settings):
    with pytest.raises(ValueError, match="Paper attention requires"):
        PaperAttentionConfig(**settings)


def test_invalid_input_shape_is_rejected():
    with pytest.raises(ValueError, match="configured RGB"):
        small_model()(torch.rand(1, 3, 64, 64), torch.ones(1, 1, 64, 64))


def test_nonzero_paper_attention_onnx_matches_pytorch(tmp_path):
    onnx = pytest.importorskip("onnx")
    runtime = pytest.importorskip("onnxruntime")
    torch.manual_seed(907)
    model = small_model().eval()
    activate_predictions(model)
    image = torch.rand(1, 3, 128, 128)
    mask = torch.ones(1, 1, 128, 128)
    checkpoint = tmp_path / "paper.onnx"
    torch.onnx.export(
        model,
        (image, mask),
        checkpoint,
        input_names=["image", "mask"],
        output_names=["coordinates", "shape"],
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(checkpoint))
    session = runtime.InferenceSession(
        str(checkpoint), providers=["CPUExecutionProvider"]
    )
    actual = session.run(None, {"image": image.numpy(), "mask": mask.numpy()})

    with torch.no_grad():
        expected = model(image, mask)

    for exported, native in zip(actual, expected):
        np.testing.assert_allclose(exported, native.numpy(), atol=3e-6, rtol=3e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_paper_attention_cuda_gradients_are_finite_and_deterministic():
    torch.manual_seed(911)
    model = small_model().cuda().train()
    activate_predictions(model)
    image = torch.rand(2, 3, 128, 128, device="cuda")
    mask = torch.ones(2, 1, 128, 128, device="cuda")
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    gradients = []

    try:
        for _ in range(2):
            model.zero_grad(set_to_none=True)
            prediction = model.training_predictions(image, mask)[-1]
            prediction.square().mean().backward()
            values = [
                parameter.grad.detach().clone() for parameter in model.parameters()
            ]
            assert all(torch.isfinite(value).all() for value in values)
            gradients.append(values)
    finally:
        torch.use_deterministic_algorithms(previous)

    for first, second in zip(*gradients):
        torch.testing.assert_close(first, second, atol=0, rtol=0)


@pytest.mark.parametrize(
    "backend, model_kind, accepted",
    [
        ("paper-attention", "paper-attention", True),
        ("unet", "unet", True),
        ("unet-forward", "unet-forward", True),
        ("paper-attention", "unet", False),
        ("unet", "paper-attention", False),
        ("unet-forward", "paper-attention", False),
        ("fold-regions", "fold-regions", True),
        ("fold-regions", "unet", False),
        ("unet", "fold-regions", False),
    ],
)
def test_scanner_checks_checkpoint_architecture_before_running(
    monkeypatch, tmp_path, backend, model_kind, accepted
):
    from types import SimpleNamespace

    import oneshotscan.pipeline.scanner as scanner

    if model_kind == "paper-attention":
        model = small_model().eval()
    else:
        model = create_geometry_model(model_kind, input_size=128, dense_channels=16)

    checkpoint = tmp_path / "geometry.pt"
    save_geometry_checkpoint(
        checkpoint, model, {"training_sources": ["doc3d", "uvdoc-raw"]}
    )
    assets = SimpleNamespace(
        boundary=checkpoint, aspect=checkpoint, roi=checkpoint, grid=checkpoint
    )
    monkeypatch.setattr(scanner, "require_assets", lambda value: None)
    monkeypatch.setattr(
        scanner,
        "load_boundary_checkpoint",
        lambda value: (torch.nn.Identity(), {"training_sources": ["uvdoc-raw"]}),
    )
    monkeypatch.setattr(
        scanner,
        "load_image_aspect_checkpoint",
        lambda value: (torch.nn.Identity(), {"training_sources": ["uvdoc-raw"]}),
    )
    monkeypatch.setattr(
        scanner,
        "load_roi_checkpoint",
        lambda value: (torch.nn.Identity(), {"training_sources": ["uvdoc-raw"]}),
    )

    if accepted:
        initialized = scanner.GeometryScanner(assets, grid_backend=backend)
        assert type(initialized.grid.model) is type(model)
        assert "paper-query" in scanner.grid_backend_name("paper-attention")
    else:
        with pytest.raises(ValueError, match="architecture differs"):
            scanner.GeometryScanner(assets, grid_backend=backend)

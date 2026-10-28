"""Global source-location distributions and the shared geometry contracts."""

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
from torch.nn import functional as F

from oneshotscan.geometry.dense_map import load_dense_checkpoint
from oneshotscan.geometry.map_training import (
    create_geometry_model,
    save_geometry_checkpoint,
)
from oneshotscan.geometry.spatial_correspondence import (
    SpatialCorrespondenceConfig,
    SpatialCorrespondenceMap,
    correspondence_supervision,
    source_location_loss,
)
from oneshotscan.pipeline.scanner import grid_backend_name


def small_model():
    torch.manual_seed(937)
    return SpatialCorrespondenceMap(
        SpatialCorrespondenceConfig(
            input_size=128,
            grid_rows=17,
            grid_cols=13,
            base_channels=16,
            token_channels=32,
            query_rows=7,
            query_cols=5,
            query_layers=1,
        )
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"query_rows": True},
        {"query_cols": 2},
        {"query_rows": 258},
        {"token_channels": 15},
        {"token_channels": 18},
        {"token_channels": 32.0},
        {"query_layers": False},
        {"query_layers": 0},
        {"query_layers": 9},
        {"refinement_steps": 1.0},
        {"refinement_steps": 0},
        {"refinement_steps": 5},
        {"likelihood_weight": True},
        {"likelihood_weight": 0},
        {"likelihood_weight": float("nan")},
        {"likelihood_weight": float("inf")},
        {"attention_layers": 1},
        {"coordinate_channels": True},
    ],
)
def test_invalid_configuration(changes):
    with pytest.raises(ValueError):
        replace(SpatialCorrespondenceConfig(), **changes)


def test_source_distribution_and_geometric_stage_shapes():
    model = small_model().eval()
    rgb = torch.rand(2, 3, 128, 128)
    mask = torch.ones(2, 1, 128, 128)

    with torch.no_grad():
        stages, distribution = model.training_predictions_with_distributions(rgb, mask)
        xy, surface = model(rgb, mask)

    assert len(stages) == 3
    assert all(stage.shape == (2, 5, 17, 13) for stage in stages)
    assert distribution["logits"].shape == (2, 35, 1024)
    assert distribution["source_hw"] == (32, 32)
    assert distribution["query_hw"] == (7, 5)
    assert all(torch.isfinite(stage).all() for stage in stages)
    torch.testing.assert_close(xy, stages[-1][:, :2])
    torch.testing.assert_close(surface, stages[-1][:, 2:])


@pytest.mark.parametrize("invalid", ["channels", "input_size", "mask", "batch"])
def test_rejects_incompatible_capture_shapes(invalid):
    model = small_model()
    rgb = torch.rand(2, 3, 128, 128)
    mask = torch.ones(2, 1, 128, 128)

    if invalid == "channels":
        rgb = rgb[:, :2]
    elif invalid == "input_size":
        rgb = rgb[:, :, :96, :96]
    elif invalid == "mask":
        mask = mask[:, :, :96, :96]
    else:
        mask = mask[:1]

    with pytest.raises(ValueError):
        model(rgb, mask)


def test_bilinear_targets_match_exact_soft_cross_entropy():
    logits = torch.tensor([[[1.0, 2.0, -1.0, 0.5]]], requires_grad=True)
    target = torch.tensor([[[[0.25]], [[0.75]]]])
    expected_weights = torch.tensor([[[0.1875, 0.0625, 0.5625, 0.1875]]])
    expected = -(logits.log_softmax(-1) * expected_weights).sum()
    actual, components = source_location_loss(logits, target, (2, 2))
    actual.backward()

    torch.testing.assert_close(actual, expected)
    assert components["source_location_outside_fraction"].item() == 0
    assert torch.isfinite(logits.grad).all()


def test_auxiliary_boundary_targets_retain_every_query_and_original_labels():
    logits = torch.zeros(1, 2, 4, requires_grad=True)
    target = torch.tensor([[[[-0.5, 1.5]], [[0.0, 1.0]]]])
    original = target.clone()
    loss, components = source_location_loss(logits, target, (2, 2))
    loss.backward()

    assert components["source_location_outside_fraction"].item() == 1
    assert logits.grad[0, 0, 0] < 0
    assert logits.grad[0, 1, 3] < 0
    assert torch.isfinite(logits.grad).all()
    torch.testing.assert_close(target, original, rtol=0, atol=0)


@pytest.mark.parametrize(
    "logits_shape,target_shape,source_hw",
    [
        ((1, 2, 4), (1, 2, 1, 1), (2, 2)),
        ((1, 1, 4), (1, 3, 1, 1), (2, 2)),
        ((1, 1, 3), (1, 2, 1, 1), (2, 2)),
        ((1, 1, 4), (1, 2, 1, 1), (1, 4)),
    ],
)
def test_source_likelihood_rejects_mismatched_targets(
    logits_shape, target_shape, source_hw
):
    with pytest.raises(ValueError):
        source_location_loss(
            torch.zeros(logits_shape), torch.zeros(target_shape), source_hw
        )


def test_training_reaches_spatial_encoder_and_query_localizer():
    model = small_model().train()
    rgb = torch.rand(2, 3, 128, 128)
    mask = torch.ones(2, 1, 128, 128)
    stages, distribution = model.training_predictions_with_distributions(rgb, mask)
    target = model.material_coordinates.expand(2, -1, -1, -1) * 0.8 + 0.1
    likelihood, components = correspondence_supervision(
        distribution, target, model.config
    )
    expected_target = F.interpolate(
        target, size=model.config.query_hw, mode="bilinear", align_corners=True
    )
    expected, _ = source_location_loss(
        distribution["logits"], expected_target, distribution["source_hw"]
    )
    position = sum((stage[:, :2] - target).square().mean() for stage in stages)
    (likelihood + position).backward()

    torch.testing.assert_close(likelihood, expected * model.config.likelihood_weight)
    assert torch.isfinite(likelihood)
    assert components["source_location_outside_fraction"].item() == 0

    for parameter in (
        model.source_projection.weight,
        model.query_projection.weight,
        model.key_projection.weight,
        model.paper_queries,
        model.refinement[-1].weight,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_shared_checkpoint_round_trip_factory_and_backend(tmp_path):
    model = small_model().eval()
    checkpoint = tmp_path / "spatial.pt"
    metadata = {"capture_input": "ordinary unmarked RGB", "experimental": True}
    save_geometry_checkpoint(checkpoint, model, metadata)
    restored, restored_metadata = load_dense_checkpoint(checkpoint)
    rgb = torch.rand(1, 3, 128, 128)
    mask = torch.ones(1, 1, 128, 128)

    with torch.no_grad():
        expected = model(rgb, mask)
        actual = restored(rgb, mask)

    assert type(restored) is SpatialCorrespondenceMap
    assert restored.config == model.config
    assert restored_metadata == metadata

    for expected_field, actual_field in zip(expected, actual, strict=True):
        torch.testing.assert_close(actual_field, expected_field, rtol=0, atol=0)

    factory_model = create_geometry_model(
        "spatial-correspondence", input_size=128, dense_channels=16
    )
    assert type(factory_model) is SpatialCorrespondenceMap
    assert factory_model.config.grid_hw == (177, 121)
    assert "source-location" in grid_backend_name("spatial-correspondence")

    with pytest.raises(ValueError, match="encoder settings"):
        create_geometry_model("spatial-correspondence", image_latent=512)

    with pytest.raises(ValueError, match="encoder settings"):
        create_geometry_model("spatial-correspondence", attention_layers=1)

    with pytest.raises(ValueError, match="coarse checkpoint"):
        create_geometry_model("spatial-correspondence", coarse_checkpoint=checkpoint)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_source_likelihood_and_coordinate_gradients_are_finite():
    model = small_model().cuda().train()
    rgb = torch.rand(2, 3, 128, 128, device="cuda")
    mask = torch.ones(2, 1, 128, 128, device="cuda")
    stages, distribution = model.training_predictions_with_distributions(rgb, mask)
    target = model.material_coordinates.expand(2, -1, -1, -1) * 0.8 + 0.1
    likelihood, _ = correspondence_supervision(distribution, target, model.config)
    position = sum((stage[:, :2] - target).square().mean() for stage in stages)
    (likelihood + position).backward()

    assert torch.isfinite(likelihood)

    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()

    assert model.source_projection.weight.grad.abs().sum() > 0
    assert model.query_projection.weight.grad.abs().sum() > 0


def test_native_inference_uses_shared_material_contract():
    import numpy as np

    from oneshotscan.geometry.foreground import isolate_foreground
    from oneshotscan.geometry.map_inference import predict_backward_map

    model = small_model().eval()
    photo = np.zeros((192, 160, 3), dtype=np.float32)
    photo[12:180, 10:150] = 0.7
    mask = np.zeros(photo.shape[:2], dtype=bool)
    mask[12:180, 10:150] = True
    boundary = {"mask": mask}
    foreground = isolate_foreground(photo, boundary, input_size=128)
    image = torch.from_numpy(foreground.rgb.transpose(2, 0, 1).copy())[None]
    foreground_mask = torch.from_numpy(foreground.mask.copy())[None, None].float()

    with torch.no_grad():
        expected_xy, _ = model(image, foreground_mask)

    result = predict_backward_map(model, photo, boundary)
    transform = foreground.unit_to_photo
    xy = expected_xy[0].permute(1, 2, 0).numpy()
    expected_photo = xy @ transform[:2, :2].T + transform[:2, 2]

    np.testing.assert_allclose(result["xy"], expected_photo, atol=2e-5)
    assert result["xy"].shape == (17, 13, 2)
    assert result["diagnostics"]["grid_hw"] == [17, 13]
    assert result["diagnostics"]["rgb_encoder_evaluations"] == 1
    assert result["diagnostics"]["global_image_vector_used"] is False
    assert model.material is model.material_coordinates


def test_mapping_description_does_not_add_checkpoint_state():
    model = small_model()
    state = model.state_dict()
    description = model.describe_mapping()

    assert description["refinement_iterations"] == model.config.refinement_steps
    assert description["source_location_candidates"] == "all encoded source cells"
    assert not any("material" in name for name in state)
    assert set(model.state_dict()) == set(state)

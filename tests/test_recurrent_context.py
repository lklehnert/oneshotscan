from dataclasses import asdict

import numpy as np
import pytest
import torch

from oneshotscan.geometry.recurrent import (
    RecurrentBackwardNet,
    RecurrentMapConfig,
    initialize_recurrent,
    load_recurrent_checkpoint,
    sample_neighborhood,
    save_recurrent_checkpoint,
)
from oneshotscan.geometry.map_training import orientation_loss


def config(**settings):
    return RecurrentMapConfig(
        input_size=128, grid_rows=13, grid_cols=9, iterations=2, **settings
    )


def activated_model(settings):
    model = RecurrentBackwardNet(settings).eval()
    torch.nn.init.normal_(model.coarse.weight, std=0.002)
    torch.nn.init.normal_(model.update.output[-1].weight, std=0.01)
    return model


def test_neighborhood_lookup_retains_center_and_orders_spatial_offsets():
    row, column = torch.meshgrid(torch.arange(5), torch.arange(7), indexing="ij")
    field = torch.stack((column, row))[None].float()
    query = torch.tensor([[[0.5, 0.5], [0, 0]]])
    actual = sample_neighborhood(field, query, radius=1).reshape(1, 2, 9, 2)
    expected = torch.tensor(
        [[3, 2], [2, 2], [4, 2], [3, 1], [3, 3], [2, 1], [4, 1], [2, 3], [4, 3]],
        dtype=torch.float32,
    )
    torch.testing.assert_close(actual[0, 0], expected)
    assert actual[0, 1].min() >= 0
    assert actual[0, 1].max() <= 1
    torch.testing.assert_close(sample_neighborhood(field, query, 0), actual[:, :, 0])


@pytest.mark.parametrize("spatial", [False, True])
def test_warm_start_preserves_nonzero_predictions_with_new_context(tmp_path, spatial):
    torch.manual_seed(43)
    original = activated_model(config())
    checkpoint = tmp_path / "original.pt"
    metadata = {"training_sources": ["doc3d", "uvdoc-raw"], "best_step": 5000}
    save_recurrent_checkpoint(checkpoint, original, metadata)
    extended = RecurrentBackwardNet(
        config(neighborhood_radius=2, spatial_initialization=spatial)
    ).eval()
    receipt = initialize_recurrent(extended, checkpoint)
    rgb = torch.rand(2, 3, 128, 128)
    mask = torch.ones(2, 1, 128, 128)

    with torch.no_grad():
        expected = original(rgb, mask)
        actual = extended(rgb, mask)

    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value, reference, atol=2e-6, rtol=2e-6)

    assert receipt["source_metadata"] == metadata
    assert set(receipt["transferred_tensors"]) == set(original.state_dict())


def test_warm_start_does_not_silently_remove_trained_context(tmp_path):
    original = activated_model(config(neighborhood_radius=2))
    checkpoint = tmp_path / "original.pt"
    save_recurrent_checkpoint(checkpoint, original, {})

    with pytest.raises(ValueError, match="trained neighborhood"):
        initialize_recurrent(RecurrentBackwardNet(config()), checkpoint)

    original = activated_model(config(spatial_initialization=True))
    save_recurrent_checkpoint(checkpoint, original, {})

    with pytest.raises(ValueError, match="trained spatial"):
        initialize_recurrent(RecurrentBackwardNet(config()), checkpoint)


def test_old_checkpoint_without_new_config_fields_remains_loadable(tmp_path):
    model = activated_model(config())
    previous_config = asdict(model.config)
    previous_config.pop("neighborhood_radius")
    previous_config.pop("spatial_initialization")
    previous_config.pop("encoder_width")
    path = tmp_path / "legacy.pt"
    torch.save(
        {
            "schema": "oneshotscan-recurrent-backward-map-v1",
            "config": previous_config,
            "state_dict": model.state_dict(),
            "metadata": {"training_sources": ["doc3d", "uvdoc-raw"]},
        },
        path,
    )
    recovered, _ = load_recurrent_checkpoint(path)
    assert recovered.config.neighborhood_radius == 0
    assert recovered.config.spatial_initialization is False
    assert recovered.config.encoder_width == 1

    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(recovered.state_dict()[name], tensor)


def test_orientation_penalty_checks_both_halves_and_preserves_true_creases():
    model = RecurrentBackwardNet(config())
    flat = model.material.clone()
    folded = flat.clone()
    folded[:, 0] = torch.where(
        folded[:, 0] < 0.5, folded[:, 0], 0.5 + (folded[:, 0] - 0.5) * 0.2
    )
    assert orientation_loss(flat, flat) == 0
    assert orientation_loss(folded, folded) == 0
    inverted = flat.clone()
    inverted[:, :, 5, 5] = inverted[:, :, 6, 6] + 0.1
    inverted.requires_grad_()
    loss = orientation_loss(inverted, flat)
    loss.backward()
    assert loss > 0
    assert torch.isfinite(inverted.grad).all()
    assert inverted.grad.abs().sum() > 0


def test_new_spatial_branch_and_neighborhood_receive_training_gradients(tmp_path):
    torch.manual_seed(51)
    original = activated_model(config())
    checkpoint = tmp_path / "original.pt"
    save_recurrent_checkpoint(checkpoint, original, {})
    model = RecurrentBackwardNet(
        config(neighborhood_radius=2, spatial_initialization=True)
    ).train()
    initialize_recurrent(model, checkpoint)
    rgb = torch.rand(2, 3, 128, 128)
    mask = torch.ones(2, 1, 128, 128)
    xy, shape = model(rgb, mask)
    ((xy - model.material - 0.02).square().mean() + shape.square().mean()).backward()
    final_spatial = model.spatial_initializer.fusion[-1].weight.grad
    assert final_spatial is not None
    assert final_spatial.abs().sum() > 0
    context_columns = model.config.hidden_channels + model.config.feature_channels
    local_weights = model.update.gates[-1].weight.grad
    new_features = local_weights[:, context_columns:-7]
    assert torch.isfinite(new_features).all()
    assert new_features.abs().sum() > 0


@pytest.mark.parametrize(
    "settings",
    [
        {"neighborhood_radius": True},
        {"neighborhood_radius": -1},
        {"neighborhood_radius": 5},
        {"spatial_initialization": 1},
        {"encoder_width": True},
        {"encoder_width": 0},
        {"encoder_width": 4},
    ],
)
def test_context_configuration_is_strict(settings):
    with pytest.raises(ValueError, match="Invalid recurrent"):
        config(**settings)


def test_context_model_exports_with_nonzero_spatial_and_neighbor_predictions(tmp_path):
    onnx = pytest.importorskip("onnx")
    runtime = pytest.importorskip("onnxruntime")
    model = activated_model(config(neighborhood_radius=2, spatial_initialization=True))
    torch.nn.init.normal_(model.spatial_initializer.fusion[-1].weight, std=0.01)
    rgb = torch.rand(1, 3, 128, 128)
    mask = torch.ones(1, 1, 128, 128)
    path = tmp_path / "context.onnx"
    torch.onnx.export(
        model,
        (rgb, mask),
        str(path),
        opset_version=17,
        input_names=["rgb", "mask"],
        output_names=["source_xy", "relative_xyz"],
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(path))
    session = runtime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"rgb": rgb.numpy(), "mask": mask.numpy()})

    with torch.no_grad():
        expected = model(rgb, mask)

    for value, reference in zip(actual, expected):
        np.testing.assert_allclose(value, reference.numpy(), atol=2e-6, rtol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_context_lookup_and_topology_backward_are_cuda_deterministic():
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        model = (
            activated_model(config(neighborhood_radius=2, spatial_initialization=True))
            .cuda()
            .train()
        )
        rgb = torch.rand(2, 3, 128, 128, device="cuda")
        mask = torch.ones(2, 1, 128, 128, device="cuda")
        xy, shape = model(rgb, mask)
        loss = xy.square().mean() + shape.square().mean()
        loss = loss + orientation_loss(xy, model.material)
        loss.backward()
        gradients = [
            value.grad for value in model.parameters() if value.grad is not None
        ]
        assert gradients
        assert all(torch.isfinite(value).all() for value in gradients)
    finally:
        torch.use_deterministic_algorithms(previous)


@pytest.mark.parametrize("width", [2, 3])
def test_wider_encoder_has_trainable_spatial_context_and_round_trips(tmp_path, width):
    settings = config(
        encoder_width=width, spatial_initialization=True, neighborhood_radius=2
    )
    model = activated_model(settings).train()
    torch.nn.init.normal_(model.spatial_initializer.fusion[-1].weight, std=0.01)
    rgb = torch.rand(2, 3, 128, 128)
    mask = torch.ones(2, 1, 128, 128)
    xy, shape = model(rgb, mask)
    (xy.square().mean() + shape.square().mean()).backward()
    gradients = [parameter.grad for parameter in model.parameters()]
    assert all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert model.encoder.blocks[0].parameters().__next__().grad.abs().sum() > 0

    model.eval()
    path = tmp_path / "wider.pt"
    save_recurrent_checkpoint(path, model, {"test": True})
    restored, metadata = load_recurrent_checkpoint(path)
    assert restored.config == settings
    assert metadata == {"test": True}

    with torch.no_grad():
        expected = model(rgb, mask)
        actual = restored(rgb, mask)

    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value, reference, atol=0, rtol=0)


def test_checkpoint_transfer_rejects_different_encoder_capacity(tmp_path):
    source = activated_model(config())
    path = tmp_path / "original.pt"
    save_recurrent_checkpoint(path, source, {})

    with pytest.raises(ValueError, match="matching base dimensions"):
        initialize_recurrent(RecurrentBackwardNet(config(encoder_width=2)), path)


def test_four_corner_penalty_detects_concavity_missed_by_diagonal_triangles():
    from oneshotscan.geometry.map_training import cell_jacobians

    flat = torch.tensor([[[[0.0, 1.0], [0.0, 1.0]], [[0.0, 0.0], [1.0, 1.0]]]])
    concave = flat.clone()
    concave[:, :, 0, 1] = torch.tensor([0.1, 0.2])
    determinants = cell_jacobians(concave)
    assert determinants[0, 0] > 0
    assert determinants[0, 3] > 0
    assert determinants[0, 1] < 0
    concave.requires_grad_()
    loss = orientation_loss(concave, flat)
    loss.backward()
    assert loss > 0
    assert torch.isfinite(concave.grad).all()
    assert concave.grad.abs().sum() > 0


def test_four_corner_determinants_bound_the_entire_bilinear_cell():
    from oneshotscan.geometry.map_training import cell_jacobians

    torch.manual_seed(73)
    grid = torch.rand(7, 2, 2, 2, dtype=torch.float64)
    corners = cell_jacobians(grid).flatten(1)

    for row in torch.linspace(0, 1, 9, dtype=grid.dtype):
        for column in torch.linspace(0, 1, 9, dtype=grid.dtype):
            horizontal = (1 - row) * (grid[:, :, 0, 1] - grid[:, :, 0, 0])
            horizontal += row * (grid[:, :, 1, 1] - grid[:, :, 1, 0])
            vertical = (1 - column) * (grid[:, :, 1, 0] - grid[:, :, 0, 0])
            vertical += column * (grid[:, :, 1, 1] - grid[:, :, 0, 1])
            actual = (
                horizontal[:, 0] * vertical[:, 1] - horizontal[:, 1] * vertical[:, 0]
            )
            assert (actual >= corners.min(1).values - 1e-12).all()
            assert (actual <= corners.max(1).values + 1e-12).all()

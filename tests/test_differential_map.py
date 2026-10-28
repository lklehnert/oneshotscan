import pytest
import torch
from torch.nn import functional as F

from oneshotscan.geometry.dense_map import load_dense_checkpoint
from oneshotscan.geometry.differential_map import (
    DifferentialBackwardMap,
    DifferentialMapConfig,
    ScreenedMapIntegration,
    derivative_supervision,
)
from oneshotscan.geometry.map_training import (
    create_geometry_model,
    save_geometry_checkpoint,
)


def edge_derivatives(field):
    height, width = field.shape[-2:]
    horizontal = (field[..., 1:] - field[..., :-1]) * (width - 1)
    vertical = (field[..., 1:, :] - field[..., :-1, :]) * (height - 1)
    return horizontal, vertical


def small_model():
    return DifferentialBackwardMap(
        DifferentialMapConfig(
            input_size=128, grid_rows=17, grid_cols=13, base_channels=16
        )
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"anchor_strength": 0},
        {"anchor_strength": True},
        {"anchor_strength": float("nan")},
        {"derivative_range": -1},
        {"derivative_range": float("inf")},
        {"derivative_range": 17},
    ],
)
def test_invalid_differential_configuration(settings):
    with pytest.raises(ValueError, match="configuration"):
        DifferentialMapConfig(**settings)


@pytest.mark.parametrize("grid_hw", [(17, 13), (13, 17)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_recovers_known_piecewise_linear_map_without_smoothing_fold(grid_hw, dtype):
    height, width = grid_hw
    y, x = torch.meshgrid(
        torch.linspace(0, 1, height, dtype=dtype),
        torch.linspace(0, 1, width, dtype=dtype),
        indexing="ij",
    )
    folded_x = 0.1 + 0.6 * x + 0.4 * F.relu(x - 0.5)
    folded_y = 0.08 + 0.8 * y + 0.15 * F.relu(x - 0.5)
    target = torch.stack((folded_x, folded_y))[None]
    horizontal, vertical = edge_derivatives(target)
    solver = ScreenedMapIntegration(grid_hw)
    restored = solver(target, horizontal, vertical)
    tolerance = 2e-6 if dtype == torch.float32 else 2e-11

    torch.testing.assert_close(restored, target, atol=tolerance, rtol=0)
    torch.testing.assert_close(
        edge_derivatives(restored)[0], horizontal, atol=tolerance * width, rtol=0
    )
    assert sum(parameter.numel() for parameter in solver.parameters()) == 0


def test_inconsistent_derivatives_minimize_the_declared_objective():
    torch.manual_seed(72)
    anchor = torch.rand(2, 2, 9, 7, dtype=torch.float64)
    horizontal = torch.randn(2, 2, 9, 6, dtype=torch.float64)
    vertical = torch.randn(2, 2, 8, 7, dtype=torch.float64)
    strength = 0.7
    solver = ScreenedMapIntegration((9, 7), anchor_strength=strength)
    solution = solver(anchor, horizontal, vertical).requires_grad_()
    actual_horizontal, actual_vertical = edge_derivatives(solution)
    objective = (
        (actual_horizontal - horizontal).square().sum()
        + (actual_vertical - vertical).square().sum()
        + strength * (solution - anchor).square().sum()
    )
    residual = torch.autograd.grad(objective, solution)[0]

    assert residual.abs().max() < 2e-11


def test_solver_gradients_reach_anchor_and_both_derivative_fields():
    torch.manual_seed(73)
    anchor = torch.rand(1, 2, 9, 7, requires_grad=True)
    horizontal = torch.rand(1, 2, 9, 6, requires_grad=True)
    vertical = torch.rand(1, 2, 8, 7, requires_grad=True)
    result = ScreenedMapIntegration((9, 7))(anchor, horizontal, vertical)
    result.square().sum().backward()

    for field in (anchor, horizontal, vertical):
        assert field.grad is not None
        assert torch.isfinite(field.grad).all()
        assert field.grad.abs().sum() > 0


def test_zero_heads_reproduce_identity_at_the_declared_grid():
    model = small_model().eval()
    image = torch.rand(2, 3, 128, 128)
    mask = torch.ones(2, 1, 128, 128)

    with torch.no_grad():
        field, horizontal, vertical = model.fields_with_derivatives(image, mask)
        xy, shape = model(image, mask)

    torch.testing.assert_close(xy, model.material.expand_as(xy), atol=2e-6, rtol=0)
    assert field.shape == (2, 5, 17, 13)
    assert horizontal.shape == (2, 2, 17, 12)
    assert vertical.shape == (2, 2, 16, 13)
    assert torch.equal(shape, torch.zeros_like(shape))
    assert model.describe_mapping()["classical_integration_used"] is True
    assert model.describe_mapping()["learned_rgb_output"] is False


def test_derivative_supervision_preserves_sharp_slopes():
    torch.manual_seed(74)
    target = torch.rand(2, 2, 17, 13)
    horizontal, vertical = edge_derivatives(target)

    assert derivative_supervision(horizontal, vertical, target) == 0
    assert derivative_supervision(horizontal + 0.1, vertical, target) > 0


def test_encoder_and_derivative_heads_learn_from_the_task():
    torch.manual_seed(75)
    model = small_model().train()
    image = torch.rand(2, 3, 128, 128)
    mask = torch.ones(2, 1, 128, 128)
    target = model.material.expand(2, -1, -1, -1).clone()
    target[:, 0] += 0.05 * target[:, 1]
    target[:, 1] += 0.08 * F.relu(target[:, 0] - 0.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        field, horizontal, vertical = model.fields_with_derivatives(image, mask)
        loss = (field[:, :2] - target).square().mean() + derivative_supervision(
            horizontal, vertical, target
        )
        loss.backward()
        optimizer.step()

    assert torch.isfinite(loss)
    assert next(model.stem.parameters()).grad.abs().sum() > 0
    assert model.field.weight.grad[5:7].abs().sum() > 0
    assert model.field.weight.grad[7:9].abs().sum() > 0


def test_checkpoint_round_trip_preserves_outputs_and_configuration(tmp_path):
    model = small_model().eval()
    image = torch.rand(1, 3, 128, 128)
    mask = torch.ones(1, 1, 128, 128)
    path = tmp_path / "differential.pt"
    save_geometry_checkpoint(path, model, {"test": "derivatives"})
    restored, metadata = load_dense_checkpoint(path)

    assert type(restored) is DifferentialBackwardMap
    assert restored.config == model.config
    assert metadata == {"test": "derivatives"}

    with torch.no_grad():
        before = model(image, mask)
        after = restored(image, mask)

    for expected, actual in zip(before, after, strict=True):
        assert torch.equal(expected, actual)


def test_factory_exposes_differential_representation():
    model = create_geometry_model("differential", input_size=128, dense_channels=16)

    assert isinstance(model, DifferentialBackwardMap)
    assert model.config.grid_hw == (177, 121)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_integration_and_optimizer_step_are_finite():
    torch.manual_seed(76)
    model = small_model().cuda().train()
    image = torch.rand(2, 3, 128, 128, device="cuda")
    mask = torch.ones(2, 1, 128, 128, device="cuda")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    field, horizontal, vertical = model.fields_with_derivatives(image, mask)
    loss = field.square().mean() + horizontal.square().mean() + vertical.square().mean()
    loss.backward()
    optimizer.step()

    assert torch.isfinite(loss)
    assert torch.isfinite(model.field.weight).all()


@pytest.mark.parametrize("previous_grid_hw", [(17, 13), (9, 7)])
def test_coordinate_warm_start_preserves_a_nonidentity_map(previous_grid_hw):
    from oneshotscan.geometry.dense_map import DenseBackwardUNet, DenseMapConfig
    from oneshotscan.geometry.differential_map import initialize_from_coordinate_model

    torch.manual_seed(77)
    previous = DenseBackwardUNet(
        DenseMapConfig(
            input_size=128,
            grid_rows=previous_grid_hw[0],
            grid_cols=previous_grid_hw[1],
            base_channels=16,
        )
    ).eval()

    with torch.no_grad():
        previous.field.weight.normal_(mean=0, std=0.01)
        previous.field.bias.normal_(mean=0, std=0.1)

    model = small_model().eval()
    target_material = model.material.clone()
    initialize_from_coordinate_model(model, previous)
    assert torch.equal(model.material, target_material)
    image = torch.rand(1, 3, 128, 128)
    mask = torch.ones(1, 1, 128, 128)

    with torch.no_grad():
        expected = previous(image, mask)
        actual = model(image, mask)

    row_stride = (model.config.grid_rows - 1) // (previous_grid_hw[0] - 1)
    column_stride = (model.config.grid_cols - 1) // (previous_grid_hw[1] - 1)

    for before, after in zip(expected, actual, strict=True):
        shared_locations = after[..., ::row_stride, ::column_stride]
        torch.testing.assert_close(before, shared_locations, atol=2e-6, rtol=0)

    assert torch.count_nonzero(model.field.weight[5:]) == 0


def test_warm_start_rejects_a_different_encoder():
    from oneshotscan.geometry.dense_map import DenseBackwardUNet, DenseMapConfig
    from oneshotscan.geometry.differential_map import initialize_from_coordinate_model

    previous = DenseBackwardUNet(DenseMapConfig(base_channels=24))

    with pytest.raises(ValueError, match="encoders must match"):
        initialize_from_coordinate_model(small_model(), previous)

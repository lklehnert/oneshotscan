import pytest
import torch

from oneshotscan.geometry.cyclic_equivariance import (
    CyclicConfig,
    CyclicConv,
    CyclicLift,
    CyclicPageMap,
    SquareResize,
    cyclic_objective,
    load_cyclic_model,
    rotate_mapping,
    rotate_regular,
    save_cyclic_model,
)


@pytest.mark.parametrize("turns", [1, 2, 3])
@pytest.mark.parametrize("stride", [1, 2])
def test_lifting_and_group_convolution_obey_the_same_rotation_action(turns, stride):
    torch.manual_seed(481)
    image = torch.rand(1, 3, 17, 17, dtype=torch.float64)
    lift = CyclicLift(3, 4, kernel_size=3, stride=stride).double()
    expected = rotate_regular(lift(image), turns)
    actual = lift(torch.rot90(image, turns, dims=(-2, -1)))
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-10)

    features = torch.rand(1, 4, 3, 17, 17, dtype=torch.float64)
    convolution = CyclicConv(3, 4, stride=stride).double()
    actual = convolution(rotate_regular(features, turns))
    expected = rotate_regular(convolution(features), turns)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize("input_edge", [2, 5, 9])
def test_symmetric_interpolation_preserves_rotation_and_constant_values(input_edge):
    resize = SquareResize(input_edge, 17).double()
    features = torch.rand(1, 4, 2, input_edge, input_edge, dtype=torch.float64)
    actual = resize(rotate_regular(features, 1))
    expected = rotate_regular(resize(features), 1)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-10)
    constant = resize(torch.ones_like(features))
    torch.testing.assert_close(constant, torch.ones_like(constant), atol=1e-7, rtol=0)


@pytest.mark.parametrize("turns", [1, 2, 3])
def test_complete_network_has_vector_map_and_signed_aspect_equivariance(turns):
    torch.manual_seed(419)
    model = CyclicPageMap(CyclicConfig(input_edge=65, grid_edge=9)).double().eval()
    image = torch.rand(1, 3, 65, 65, dtype=torch.float64)

    with torch.inference_mode():
        mapping, aspect = model(image)
        rotated_mapping, rotated_aspect = model(
            torch.rot90(image, turns, dims=(-2, -1))
        )

    torch.testing.assert_close(
        rotated_mapping, rotate_mapping(mapping, turns), atol=2e-9, rtol=1e-8
    )
    torch.testing.assert_close(
        rotated_aspect, (-1) ** turns * aspect, atol=1e-10, rtol=1e-8
    )
    assert (mapping - 0.5 - model.nominal_centered).abs().max() > 1e-7


def test_conventional_control_has_near_matched_parameters_without_exact_symmetry():
    torch.manual_seed(11)
    cyclic = CyclicPageMap(CyclicConfig(input_edge=65, grid_edge=9))
    control = CyclicPageMap(
        CyclicConfig(input_edge=65, grid_edge=9, mode="conventional-control")
    )
    cyclic_count = sum(value.numel() for value in cyclic.parameters())
    control_count = sum(value.numel() for value in control.parameters())
    assert abs(control_count / cyclic_count - 1) < 0.01
    image = torch.rand(1, 3, 65, 65)

    with torch.inference_mode():
        mapping, aspect = control(image)
        rotated, rotated_aspect = control(torch.rot90(image, 1, dims=(-2, -1)))

    assert (rotated - rotate_mapping(mapping, 1)).abs().max() > 1e-5
    assert not control.describe()["exact_quarter_turn_field_action"]


def test_cyclic_loss_is_independent_of_material_corner_gauge():
    v, u = torch.meshgrid(
        torch.linspace(0, 1, 9), torch.linspace(0, 1, 9), indexing="ij"
    )
    target = (0.1 + 0.8 * torch.stack((u, v), dim=-1))[None]
    prediction = (target + 0.002, torch.tensor([0.45]))
    aspect = torch.tensor([0.4])
    original, _ = cyclic_objective(prediction, target, aspect)
    rotated, _ = cyclic_objective(
        prediction, torch.rot90(target, 1, dims=(1, 2)), -aspect
    )
    torch.testing.assert_close(original, rotated, atol=0, rtol=0)
    assert original > 0


def test_checkpoint_replay_preserves_configuration_and_exact_predictions(tmp_path):
    model = CyclicPageMap(CyclicConfig(input_edge=65, grid_edge=9)).eval()
    image = torch.rand(1, 3, 65, 65)
    path = tmp_path / "cyclic.pt"
    save_cyclic_model(path, model)
    loaded = load_cyclic_model(path).eval()

    with torch.inference_mode():
        for expected, actual in zip(model(image), loaded(image)):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    assert loaded.config == model.config


@pytest.mark.parametrize("edge", [64, 128, 256, 512])
def test_even_input_sizes_cannot_silently_break_stride_phase_equivariance(edge):
    with pytest.raises(ValueError, match="configuration"):
        CyclicConfig(input_edge=edge)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_deterministic_cuda_gradients_reach_feature_geometry_and_aspect_weights():
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        torch.manual_seed(191)
        model = CyclicPageMap(CyclicConfig(input_edge=65, grid_edge=9)).cuda()
        image = torch.rand(2, 3, 65, 65, device="cuda")
        target = 0.5 + model.nominal_centered[None].expand(2, -1, -1, -1)
        target = target + image.new_tensor([0.02, -0.01])
        loss, _ = cyclic_objective(model(image), target, image.new_tensor([0.3, -0.2]))
        loss.backward()

        for parameter in (
            model.lift[0].weight,
            model.geometry.weight,
            model.aspect.weight,
        ):
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
            assert parameter.grad.abs().sum() > 0
    finally:
        torch.use_deterministic_algorithms(previous)

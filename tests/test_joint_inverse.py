import pytest
import torch

from oneshotscan.geometry.dense_map import (
    DenseMapConfig,
    load_dense_checkpoint,
    save_dense_checkpoint,
)
from oneshotscan.geometry.joint_inverse import (
    JointInverseMap,
    forward_jacobian,
    joint_forward_loss,
    refine_inverse,
    sample_coordinates,
)
from oneshotscan.geometry.map_training import (
    create_geometry_model,
    mapping_loss,
    save_geometry_checkpoint,
)


def lattice(height, width):
    row, column = torch.meshgrid(
        torch.linspace(0, 1, height), torch.linspace(0, 1, width), indexing="ij"
    )
    return torch.stack((column, row))[None]


def small_model():
    return JointInverseMap(
        DenseMapConfig(input_size=128, grid_rows=13, grid_cols=9, base_channels=16)
    )


def test_joint_model_is_identity_at_initialization_and_masks_background():
    model = small_model().eval()
    rgb = torch.rand(2, 3, 128, 128)
    mask = torch.zeros(2, 1, 128, 128)
    mask[:, :, 10:118, 12:116] = 1
    changed = rgb * mask + torch.rand_like(rgb) * (1 - mask)

    with torch.no_grad():
        stages, forward = model.joint_predictions(rgb, mask)
        other = model(changed, mask)

    assert len(stages) == 4
    assert forward.shape == (2, 2, 128, 128)
    assert stages[-1].shape == (2, 5, 13, 9)
    expected = model.material.expand(2, -1, -1, -1)
    torch.testing.assert_close(stages[-1][:, :2], expected, rtol=0, atol=2e-6)
    torch.testing.assert_close(stages[-1][:, :2], other[0], rtol=0, atol=0)
    torch.testing.assert_close(stages[-1][:, 2:], other[1], rtol=0, atol=0)
    assert not model.describe_mapping()["annotation_inputs_used"]
    assert not model.describe_mapping()["frozen_coarse_model_used"]


@pytest.mark.parametrize("height,width", [(97, 65), (65, 97)])
def test_newton_inverts_a_continuous_piecewise_affine_kink(height, width):
    forward = lattice(257, 257)
    x = forward[:, :1].clone()
    forward[:, :1] = x + 0.3 * ((x - 0.5).abs() - 0.5)
    material = lattice(height, width)
    initial = material.clone()
    stages = refine_inverse(forward, initial, material, iterations=5)
    paper_x = material[:, :1]
    expected_x = torch.where(paper_x <= 0.35, paper_x / 0.7, (paper_x + 0.3) / 1.3)
    expected = torch.cat((expected_x, material[:, 1:]), dim=1)
    initial_error = (sample_coordinates(forward, initial) - material).square().sum(1)
    previous_error = initial_error

    for stage in stages:
        error = (sample_coordinates(forward, stage) - material).square().sum(1)
        assert torch.all(error <= previous_error + 1e-10)
        previous_error = error

    torch.testing.assert_close(stages[-1], expected, rtol=0, atol=8e-5)
    assert torch.quantile(previous_error.sqrt(), 0.95) < 1e-5


def test_finite_difference_is_one_sided_at_source_borders():
    field = lattice(65, 97)
    material = lattice(13, 9)
    horizontal, vertical = forward_jacobian(field, material)
    expected_horizontal = torch.zeros_like(material)
    expected_horizontal[:, 0] = 1
    expected_vertical = torch.zeros_like(material)
    expected_vertical[:, 1] = 1
    torch.testing.assert_close(horizontal, expected_horizontal, atol=1e-5, rtol=0)
    torch.testing.assert_close(vertical, expected_vertical, atol=1e-5, rtol=0)


@pytest.mark.parametrize("mode", ["singular", "reversed"])
def test_noninvertible_forward_fields_do_not_move_or_invent_points(mode):
    field = lattice(65, 65)

    if mode == "singular":
        field[:, :1] = 0.5
    else:
        field[:, :1] = 1 - field[:, :1]

    initial = lattice(13, 9)
    target = (initial * 0.8 + 0.1).clone()
    stages = refine_inverse(field, initial, target)

    for stage in stages:
        assert torch.isfinite(stage).all()
        torch.testing.assert_close(stage, initial, rtol=0, atol=0)


@pytest.mark.parametrize(
    "iterations,maximum_step", [(0, 0.1), (9, 0.1), (2, 0), (2, 1)]
)
def test_inverse_iteration_and_displacement_budgets_are_bounded(
    iterations, maximum_step
):
    with pytest.raises(ValueError):
        refine_inverse(
            lattice(33, 33),
            lattice(9, 9),
            lattice(9, 9),
            iterations=iterations,
            maximum_step=maximum_step,
        )


def training_batch(model):
    material = model.material
    xy = 0.1 + 0.8 * material
    xyz = torch.cat((material - 0.5, torch.zeros_like(material[:, :1])), dim=1)
    return {
        "canonical_xy": xy.permute(0, 2, 3, 1),
        "canonical_xyz": xyz.permute(0, 2, 3, 1),
        "unit_to_photo": torch.eye(3)[None],
        "photo_hw": torch.tensor([[320, 320]]),
    }


def test_both_coordinate_heads_receive_supervision_and_source_encoder_gradients():
    torch.manual_seed(743)
    model = small_model()
    rgb = torch.rand(1, 3, 128, 128)
    mask = torch.ones(1, 1, 128, 128)
    batch = training_batch(model)
    stages, forward = model.joint_predictions(rgb, mask)
    backward_loss, _ = mapping_loss(stages, batch, topology_weight=0.5)
    forward_loss, components = joint_forward_loss(forward, stages, batch)
    loss = backward_loss + forward_loss
    loss.backward()
    assert torch.isfinite(loss)
    assert set(components) == {"forward_320eq", "cycle_320eq"}
    assert model.field.weight.grad.abs().sum() > 0
    assert model.source_uv[0].weight.grad.abs().sum() > 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    stages, forward = model.joint_predictions(rgb, mask)
    forward_loss, _ = joint_forward_loss(forward, stages, batch)
    backward_loss, _ = mapping_loss(stages, batch)
    (forward_loss + backward_loss).backward()
    assert model.stem[1].path[0].weight.grad.abs().sum() > 0


def test_sampling_coordinates_clamps_before_gathering():
    field = lattice(17, 17)
    coordinates = torch.tensor([[[[-0.1, 1.2]], [[0.25, 0.75]]]])
    sampled = sample_coordinates(field, coordinates)
    torch.testing.assert_close(sampled, coordinates.clamp(0, 1))


def test_joint_checkpoint_round_trip_and_shared_training_dispatch(tmp_path):
    model = small_model().eval()
    path = tmp_path / "joint.pt"
    save_dense_checkpoint(path, model, {"test": "joint inverse"})
    restored, metadata = load_dense_checkpoint(path)
    assert type(restored) is JointInverseMap
    assert metadata == {"test": "joint inverse"}
    rgb = torch.rand(1, 3, 128, 128)
    mask = torch.ones(1, 1, 128, 128)

    with torch.no_grad():
        before = model(rgb, mask)
        after = restored(rgb, mask)

    for expected, actual in zip(before, after):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    save_geometry_checkpoint(tmp_path / "dispatch.pt", model, metadata)
    loaded, _ = load_dense_checkpoint(tmp_path / "dispatch.pt")
    assert type(loaded) is JointInverseMap


def test_joint_factory_has_dense_material_output_and_no_frozen_coarse_model():
    model = create_geometry_model(
        "joint-inverse", input_size=128, dense_channels=16, coordinate_channels=True
    )
    assert type(model) is JointInverseMap
    assert model.config.grid_hw == (177, 121)
    assert model.config.coordinate_channels

    with pytest.raises(ValueError, match="coarse checkpoint"):
        create_geometry_model("joint-inverse", coarse_checkpoint="unneeded.pt")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_joint_training_is_finite_and_deterministic():
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        torch.manual_seed(743)
        model = small_model().cuda()
        batch = {key: value.cuda() for key, value in training_batch(model).items()}
        rgb = torch.rand(1, 3, 128, 128, device="cuda")
        mask = torch.ones(1, 1, 128, 128, device="cuda")
        stages, forward = model.joint_predictions(rgb, mask)
        forward_loss, _ = joint_forward_loss(forward, stages, batch)
        backward_loss, _ = mapping_loss(stages, batch, topology_weight=0.5)
        loss = forward_loss + backward_loss
        loss.backward()
        assert torch.isfinite(loss)
        assert all(
            parameter.grad is None or torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        )
    finally:
        torch.use_deterministic_algorithms(previous)

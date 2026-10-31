from dataclasses import replace

import numpy as np
import pytest
import torch

from oneshotscan.geometry.camera_sheet import project_sheet
from oneshotscan.geometry.camera_sheet_model import (
    CameraSheetConfig,
    CameraSheetNet,
    _linear_weights,
    project_sheet_tensor,
    surface_aspect,
)


def small_config():
    return CameraSheetConfig(
        image_edge=64,
        encoder_width=8,
        latent_width=64,
        decoder_width=16,
        grid_hw=(17, 13),
    )


def test_fixed_material_resize_preserves_linear_coordinates_and_edges():
    weights = _linear_weights(96, 89)
    values = torch.linspace(-0.5, 0.5, 96)
    expected = torch.linspace(-0.5, 0.5, 89)
    torch.testing.assert_close(weights @ values, expected, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(weights.sum(-1), torch.ones(89))
    assert weights[0, 0] == weights[-1, -1] == 1


def test_surface_aspect_uses_material_arc_lengths_in_both_directions():
    y, x = torch.meshgrid(
        torch.linspace(-0.75, 0.75, 17),
        torch.linspace(-0.5, 0.5, 13),
        indexing="ij",
    )
    sheet = torch.stack((x, y, torch.zeros_like(x)))[None]
    torch.testing.assert_close(surface_aspect(sheet), torch.tensor([2 / 3]))
    torch.testing.assert_close(
        surface_aspect(torch.rot90(sheet, 1, dims=(-2, -1))), torch.tensor([1.5])
    )


def test_tensor_projection_agrees_with_native_pixel_numpy_projection():
    generator = np.random.default_rng(6173)
    sheet = generator.normal(size=(7, 5, 3)) * 0.1
    camera = np.array(
        [[1.2, 0.1, 0.05, -0.1], [0.03, 1.4, 0.1, 0.2], [0.2, 0.1, 0.3, 1]]
    )
    expected, valid, expected_depth = project_sheet(sheet, camera, (1920, 1080))
    assert valid.all()
    tensor = torch.from_numpy(sheet).permute(2, 0, 1)[None]
    predicted, depth = project_sheet_tensor(tensor, torch.from_numpy(camera)[None])
    xy = (predicted[0].permute(1, 2, 0).numpy() + 1) * [1080 / 2, 1920 / 2] - 0.5
    np.testing.assert_allclose(xy, expected, atol=1e-12)
    np.testing.assert_allclose(depth[0].numpy(), expected_depth, atol=1e-12)


def test_rgb_model_projects_complete_3d_sheet_and_infers_camera():
    model = CameraSheetNet(small_config())
    prediction = model(torch.rand(2, 3, 64, 64))
    assert prediction["sheet"].shape == (2, 3, 17, 13)
    assert prediction["camera"].shape == (2, 3, 4)
    assert prediction["grid"].shape == (2, 2, 17, 13)
    assert prediction["log_aspect"].shape == (2,)
    assert (prediction["depth"] > 0.05).all()
    torch.testing.assert_close(
        prediction["sheet"].mean(dim=(-2, -1)), torch.zeros(2, 3), atol=1e-7, rtol=0
    )
    inferred, _ = project_sheet_tensor(prediction["sheet"], prediction["camera"])
    torch.testing.assert_close(prediction["grid"], inferred, rtol=0, atol=0)
    width = (
        torch.linalg.vector_norm(torch.diff(prediction["sheet"], dim=-1), dim=1)
        .sum(-1)
        .mean(-1)
    )
    torch.testing.assert_close(width, torch.ones(2))


def test_reprojection_gradients_reach_encoder_sheet_and_camera():
    model = CameraSheetNet(small_config()).train()
    prediction = model(torch.rand(2, 3, 64, 64))
    loss = prediction["grid"].square().mean() + prediction["log_aspect"].square().mean()
    loss.backward()

    for module in (
        model.encoder,
        model.global_shape,
        model.sheet_head,
        model.camera_head,
    ):
        gradients = [parameter.grad for parameter in module.parameters()]
        assert all(
            gradient is not None and torch.isfinite(gradient).all()
            for gradient in gradients
        )
        assert sum(float(gradient.abs().sum()) for gradient in gradients) > 0


def test_safe_checkpoint_reconstructs_the_independent_model(tmp_path):
    model = CameraSheetNet(small_config()).eval()
    image = torch.rand(1, 3, 64, 64)
    path = tmp_path / "camera-sheet.pt"
    torch.save({"config": model.configuration(), "model": model.state_dict()}, path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    recovered = CameraSheetNet(CameraSheetConfig(**state["config"])).eval()
    recovered.load_state_dict(state["model"], strict=True)

    with torch.no_grad():
        expected = model(image)
        actual = recovered(image)

    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


def test_analysis_size_and_geometry_config_are_explicit():
    with pytest.raises(ValueError, match="valid camera-sheet"):
        CameraSheetNet(replace(small_config(), image_edge=100))

    model = CameraSheetNet(small_config())

    with pytest.raises(ValueError, match="configured square RGB"):
        model(torch.zeros(1, 3, 128, 64))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_camera_sheet_cuda_backward_is_finite_and_deterministic():
    torch.manual_seed(6173)
    torch.cuda.manual_seed_all(6173)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = CameraSheetNet(small_config()).cuda().train()
    image = torch.rand(2, 3, 64, 64, device="cuda")
    expected = None

    for _ in range(2):
        model.zero_grad(set_to_none=True)
        prediction = model(image)
        loss = prediction["grid"].square().mean() + prediction["sheet"].square().mean()
        loss.backward()
        gradients = {
            name: parameter.grad.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }
        assert gradients
        assert all(torch.isfinite(value).all() for value in gradients.values())

        if expected is not None:
            for name, value in gradients.items():
                torch.testing.assert_close(value, expected[name], rtol=0, atol=0)

        expected = gradients

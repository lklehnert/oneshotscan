import numpy as np
import pytest
import torch

from oneshotscan.geometry.normal_estimator import (
    NormalCameraNet,
    camera_matrices,
    normal_prediction_loss,
)
from oneshotscan.geometry.normal_estimator_data import transformed_camera_targets


@pytest.mark.parametrize("image_hw", [(64, 80), (65, 81)])
def test_normal_model_has_no_page_coordinate_head(image_hw):
    model = NormalCameraNet()
    prediction = model(torch.rand(2, 3, *image_hw))
    assert set(prediction) == {"normals", "foreground_logits", "camera_parameters"}
    assert prediction["normals"].shape == (
        2,
        3,
        (image_hw[0] + 1) // 2,
        (image_hw[1] + 1) // 2,
    )
    lengths = prediction["normals"].norm(dim=1)
    torch.testing.assert_close(lengths, torch.ones_like(lengths))
    matrices = camera_matrices(prediction["camera_parameters"], image_hw)
    assert matrices.shape == (2, 3, 3)
    assert bool((torch.linalg.det(matrices) > 0).all())


def test_new_normal_and_camera_objective_backpropagates():
    torch.manual_seed(611)
    model = NormalCameraNet()
    prediction = model(torch.rand(2, 3, 64, 64))
    targets = {
        "query_xy_normalized": torch.rand(2, 23, 2) * 2 - 1,
        "normals": torch.nn.functional.normalize(torch.rand(2, 23, 3) - 0.5, dim=-1),
        "normal_weight": torch.ones(2, 23),
        "camera_parameters": torch.tensor([[0.2, 0.1, 0.5, 0.5, 0.01]]).repeat(2, 1),
        "foreground": torch.ones(2, 1, 64, 64),
    }
    loss, components = normal_prediction_loss(prediction, targets)
    loss.backward()
    assert bool(torch.isfinite(loss))
    assert set(components) == {"normal_cosine_loss", "camera_loss", "foreground_loss"}
    gradients = [parameter.grad for parameter in model.parameters()]
    assert all(gradient is not None for gradient in gradients)
    assert all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
    assert float(model.normal_head.weight.grad.norm()) > 0
    assert float(model.camera_head[-1].weight.grad.norm()) > 0
    assert float(model.encoder[0].projection.weight.grad.norm()) > 0


def camera_fixture():
    u, v = np.meshgrid(np.linspace(-0.5, 0.5, 9), np.linspace(-0.7, 0.7, 11))
    xyz = np.stack((u, v, 3 + 0.1 * u**2 + 0.05 * v**2), axis=-1).reshape(-1, 3)
    intrinsics = np.array([[400, 0, 160], [0, 500, 120], [0, 0, 1]])
    projection = np.column_stack((intrinsics, np.zeros(3)))
    projected = xyz @ intrinsics.T
    xy = projected[:, :2] / projected[:, 2:]
    normals = np.column_stack((0.2 * xyz[:, 0], 0.1 * xyz[:, 1], -np.ones(len(xyz))))
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    return xy, normals, projection, intrinsics


def test_training_camera_targets_follow_quarter_turn():
    xy, normals, projection, _ = camera_fixture()
    augmented = np.column_stack((xy[:, 1], 319 - xy[:, 0]))
    target = transformed_camera_targets(projection, normals, xy, augmented, (320, 240))
    predicted_intrinsics = camera_matrices(
        torch.from_numpy(target["camera_parameters"])[None], (320, 240)
    )[0].numpy()
    expected_intrinsics = np.array([[500, 0, 120], [0, 400, 159], [0, 0, 1]])
    expected_normals = np.column_stack((normals[:, 1], -normals[:, 0], normals[:, 2]))
    np.testing.assert_allclose(predicted_intrinsics, expected_intrinsics, atol=5e-5)
    np.testing.assert_allclose(target["normals"], expected_normals, atol=1e-7)
    np.testing.assert_allclose(
        target["query_xy_normalized"], augmented / [239, 319] * 2 - 1, atol=1e-7
    )


def test_training_targets_follow_affine_without_rotating_normals():
    xy, normals, projection, intrinsics = camera_fixture()
    affine = np.array([[0.7, 0, 21], [0, 0.8, 15], [0, 0, 1]])
    augmented = xy * [0.7, 0.8] + [21, 15]
    target = transformed_camera_targets(projection, normals, xy, augmented, (240, 320))
    recovered = camera_matrices(
        torch.from_numpy(target["camera_parameters"])[None], (240, 320)
    )[0].numpy()
    np.testing.assert_allclose(recovered, affine @ intrinsics, atol=5e-5)
    np.testing.assert_allclose(target["normals"], normals, atol=1e-7)


def test_non_camera_image_warp_is_rejected():
    xy, normals, projection, _ = camera_fixture()
    augmented = xy.copy()
    augmented[4, 0] += 10

    with pytest.raises(ValueError, match="single camera affine"):
        transformed_camera_targets(projection, normals, xy, augmented, (240, 320))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_new_normal_estimator_cuda_gradients():
    model = NormalCameraNet().cuda()
    prediction = model(torch.rand(2, 3, 96, 96, device="cuda"))
    loss = sum(value.square().mean() for value in prediction.values())
    loss.backward()
    assert bool(torch.isfinite(loss))
    assert all(
        bool(torch.isfinite(parameter.grad).all())
        for parameter in model.parameters()
        if parameter.grad is not None
    )

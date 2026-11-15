"""Analytic camera/coordinate contracts, independent of training scores."""

import pytest
import torch

from research.raw_v3_robust.augmentation import (
    augment,
    source_homographies,
    transform_points,
    warp_images,
)


def lattice(height=17, width=13):
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, height), torch.linspace(-1, 1, width), indexing="ij"
    )
    return torch.stack((x, y))[None]


def test_identity_endpoint_rgb_and_coordinates():
    points = lattice()
    image = torch.cat(((points + 1) / 2, torch.ones_like(points[:, :1])), dim=1)
    identity = torch.eye(3)[None]
    result, support = warp_images(image, identity, torch.zeros_like(image))

    torch.testing.assert_close(result, image, atol=1e-6, rtol=0)
    torch.testing.assert_close(support, torch.ones_like(support))
    torch.testing.assert_close(transform_points(points, identity), points)


def test_forward_inverse_projective_coordinates():
    points = lattice()
    homography = torch.tensor([[[0.8, 0.1, 0.05], [-0.1, 0.9, -0.04], [0.03, 0.04, 1]]])
    transformed = transform_points(points, homography)
    recovered = transform_points(transformed, torch.linalg.inv(homography))

    torch.testing.assert_close(recovered, points, atol=3e-7, rtol=1e-6)


def test_sampled_homographies_keep_frame_inside_and_orientation():
    torch.manual_seed(11)
    matrices = source_homographies(64, device="cpu", dtype=torch.float32)
    points = lattice().expand(64, -1, -1, -1)
    transformed = transform_points(points, matrices)

    assert transformed.abs().max() <= 1.000001
    assert (torch.linalg.det(matrices) > 0).all()
    assert matrices[:, 2, :2].abs().max() <= 0.080001
    assert matrices[:, 2, :2].abs().min() > 0
    horizontal = transformed[:, :, :-1, 1:] - transformed[:, :, :-1, :-1]
    vertical = transformed[:, :, 1:, :-1] - transformed[:, :, :-1, :-1]
    determinant = horizontal[:, 0] * vertical[:, 1] - horizontal[:, 1] * vertical[:, 0]
    assert (determinant > 0).all()


def test_coordinate_rgb_ramp_uses_inverse_not_forward_matrix():
    points = lattice(65, 49)
    image = torch.cat(((points + 1) / 2, torch.zeros_like(points[:, :1])), dim=1)
    homography = torch.tensor([[[0.7, 0.0, 0.1], [0.0, 0.8, -0.1], [0.04, -0.03, 1]]])
    result, support = warp_images(image, homography, torch.zeros_like(image))
    expected = (transform_points(points, torch.linalg.inv(homography)) + 1) / 2
    interior = (support > 0.999).expand(-1, 2, -1, -1)

    torch.testing.assert_close(
        result[:, :2][interior], expected[interior], atol=2e-6, rtol=0
    )


def test_unsupported_canvas_is_explicit_background():
    image = torch.zeros(1, 3, 17, 13)
    homography = torch.diag(torch.tensor([0.5, 0.5, 1.0]))[None]
    result, support = warp_images(image, homography, torch.ones_like(image))

    torch.testing.assert_close(result[:, :, 0, 0], torch.ones(1, 3))
    assert support[0, 0, 0, 0] == 0
    assert support[0, 0, 8, 6] == 1
    assert result[0, 0, 8, 6] == 0


def test_nonpositive_projective_denominator_rejected():
    homography = torch.eye(3)[None]
    homography[:, 2, 2] = -1
    with pytest.raises(ValueError, match="denominator"):
        transform_points(lattice(), homography)


def test_augmentation_keeps_teacher_target_exactly_consistent_and_reproducible():
    image = torch.rand(2, 3, 65, 49)
    target = lattice().expand(2, -1, -1, -1).clone()
    torch.manual_seed(4)
    first = augment(image, target, target.clone())
    torch.manual_seed(4)
    second = augment(image, target, target.clone())

    for actual, expected in zip(first, second, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    torch.testing.assert_close(first[1], first[2], atol=0, rtol=0)
    assert first[0].isfinite().all()
    assert first[0].min() >= 0 and first[0].max() <= 1


def test_analytic_transform_preserves_autograd():
    points = lattice().requires_grad_()
    matrix = torch.eye(3)[None]
    transform_points(points, matrix).square().mean().backward()

    assert points.grad.isfinite().all()
    assert points.grad.abs().sum() > 0

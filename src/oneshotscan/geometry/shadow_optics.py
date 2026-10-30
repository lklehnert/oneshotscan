"""Differentiable point-light shadow geometry for new optical-cue experiments."""

import torch


def point_light_shadows(points, light, plane, *, minimum_distance=1e-8):
    """Intersect rays from a point light through surface points with a plane.

    Points have shape (..., N, 3), lights (..., 3), and planes (..., 4).
    Plane coefficients satisfy n dot x + d = 0 and have no required sign: the
    normal is oriented toward the light internally. Negating all four plane
    coefficients leaves the output unchanged. Valid occluders lie between the
    light and plane. A light on the plane has no valid shadows in this model.

    Invalid intersections retain an explicit mask; their returned coordinates
    are zero placeholders and must not be sampled.
    """
    values = (points, light, plane)

    if not all(isinstance(value, torch.Tensor) for value in values):
        raise ValueError("Shadow projection requires tensor inputs")

    if (
        points.ndim < 2
        or points.shape[-1] != 3
        or light.ndim < 1
        or light.shape[-1] != 3
        or plane.ndim < 1
        or plane.shape[-1] != 4
        or not torch.is_floating_point(points)
        or points.dtype != light.dtype
        or points.dtype != plane.dtype
        or points.device != light.device
        or points.device != plane.device
        or minimum_distance <= 0
    ):
        raise ValueError("Shadow projection requires matched floating 3D inputs")

    if not all(bool(torch.isfinite(value).all()) for value in values):
        raise ValueError("Shadow projection inputs must be finite")

    normal_length = plane[..., :3].norm(dim=-1, keepdim=True)

    if bool((normal_length <= minimum_distance).any()):
        raise ValueError("A supporting plane requires a nonzero normal")

    normal = plane[..., :3] / normal_length
    offset = plane[..., 3] / normal_length[..., 0]
    light_distance = (light * normal).sum(dim=-1) + offset
    orientation = torch.where(light_distance < 0, -1.0, 1.0)
    normal = normal * orientation.unsqueeze(-1)
    offset = offset * orientation
    light_distance = light_distance.abs()
    point_distance = (points * normal.unsqueeze(-2)).sum(dim=-1) + offset.unsqueeze(-1)
    direction = points - light.unsqueeze(-2)
    denominator = (direction * normal.unsqueeze(-2)).sum(dim=-1)
    safe_denominator = torch.where(
        denominator.abs() > minimum_distance, denominator, torch.ones_like(denominator)
    )
    ray_parameter = -light_distance.unsqueeze(-1) / safe_denominator
    valid = (
        (light_distance.unsqueeze(-1) > minimum_distance)
        & (point_distance > minimum_distance)
        & (denominator < -minimum_distance)
        & (ray_parameter > 1)
    )
    projected = light.unsqueeze(-2) + ray_parameter.unsqueeze(-1) * direction
    projected = torch.where(valid.unsqueeze(-1), projected, torch.zeros_like(projected))
    return projected, valid


def pinhole_project(points, intrinsics, rotation, translation, *, near_plane=1e-8):
    """Project known 3D geometry for training/diagnostics, with visible support.

    Supplied camera parameters belong to this renderer API. Scanner inference
    cannot receive calibration from its caller.
    """
    values = (points, intrinsics, rotation, translation)

    if not all(isinstance(value, torch.Tensor) for value in values):
        raise ValueError("Pinhole rendering requires tensor inputs")

    if (
        points.ndim < 2
        or points.shape[-1] != 3
        or intrinsics.ndim < 2
        or intrinsics.shape[-2:] != (3, 3)
        or rotation.ndim < 2
        or rotation.shape[-2:] != (3, 3)
        or translation.ndim < 1
        or translation.shape[-1] != 3
        or near_plane <= 0
    ):
        raise ValueError(
            "Pinhole rendering requires points and matched camera matrices"
        )

    if (
        not all(torch.is_floating_point(value) for value in values)
        or not all(value.dtype == points.dtype for value in values)
        or not all(value.device == points.device for value in values)
        or not all(bool(torch.isfinite(value).all()) for value in values)
    ):
        raise ValueError(
            "Pinhole rendering inputs require matched finite floating tensors"
        )

    camera_points = torch.matmul(points, rotation.transpose(-1, -2))
    camera_points = camera_points + translation.unsqueeze(-2)
    projected = torch.matmul(camera_points, intrinsics.transpose(-1, -2))
    valid = (camera_points[..., 2] > near_plane) & (
        projected[..., 2].abs() > near_plane
    )
    denominator = torch.where(
        valid, projected[..., 2], torch.ones_like(projected[..., 2])
    )
    xy = projected[..., :2] / denominator.unsqueeze(-1)
    xy = torch.where(valid.unsqueeze(-1), xy, torch.zeros_like(xy))
    return xy, valid

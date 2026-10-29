"""Differentiable projection of the new classical folded-ribbon surface."""

import math

import torch


def ribbon_parameters(camera, *, device="cpu", dtype=torch.float32):
    angles = torch.as_tensor(camera.angles, dtype=dtype, device=device)

    if (
        angles.ndim != 1
        or not len(angles)
        or angles[0] != 0
        or not torch.isfinite(angles).all()
        or not math.isfinite(camera.focal)
        or camera.focal <= 0
        or not math.isfinite(camera.height)
        or camera.height <= 0
        or len(camera.translation) != 3
        or camera.translation[2] <= 0
    ):
        raise ValueError(
            "Differentiable ribbon encoding requires the zero-first-angle gauge "
            "and positive focal length, height and camera depth"
        )

    parameters = torch.cat(
        (
            torch.as_tensor(camera.rotation, dtype=dtype, device=device),
            torch.as_tensor(camera.translation[:2], dtype=dtype, device=device),
            torch.as_tensor(
                [
                    camera.translation[2],
                    camera.focal / max(camera.image_hw),
                    camera.height,
                ],
                dtype=dtype,
                device=device,
            ).log(),
            angles[1:],
        )
    )

    if parameters.shape != (len(angles) + 7,) or not torch.isfinite(parameters).all():
        raise ValueError("Ribbon parameters must have finite matching shapes")

    return parameters


def rotation_matrix(vector):
    x, y, z = vector.unbind()
    zero = vector.new_zeros(())
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(3, 3)
    angle = torch.linalg.vector_norm(vector)
    first = torch.sinc(angle / math.pi)
    second = 0.5 * torch.sinc(angle / (2 * math.pi)).square()
    return (
        torch.eye(3, device=vector.device, dtype=vector.dtype)
        + first * skew
        + second * (skew @ skew)
    )


def project_ribbon(parameters, uv, image_hw, *, strips):
    """Project the same exact material-arclength model as RibbonCamera."""
    if parameters.ndim != 1 or len(parameters) != strips + 7 or uv.shape[-1] != 2:
        raise ValueError(
            "Ribbon parameters and material-coordinate shapes do not match"
        )

    height = parameters[7].exp()
    angles = torch.cat((parameters.new_zeros(1), parameters[8:]))
    widths = (
        uv[..., 0, None]
        - torch.arange(strips, device=uv.device, dtype=uv.dtype) / strips
    ).clamp(0, 1 / strips)
    center_widths = (
        0.5 - torch.arange(strips, device=uv.device, dtype=uv.dtype) / strips
    ).clamp(0, 1 / strips)
    x = (widths - center_widths) @ angles.cos()
    z = (widths - center_widths) @ angles.sin()
    y = (uv[..., 1] - 0.5) * height
    points = torch.stack((x, y, z), dim=-1)
    translation = torch.cat((parameters[3:5], parameters[5:6].exp()))
    camera = points @ rotation_matrix(parameters[:3]).T + translation
    depth = camera[..., 2]
    center = uv.new_tensor(image_hw[::-1]) / 2 - 0.5
    focal = parameters[6].exp() * max(image_hw)
    projected = camera[..., :2] / depth.clamp_min(1e-6)[..., None] * focal + center
    return projected, depth


def nearest_curve_squared(points, curve):
    edges = torch.diff(curve, dim=0)
    displacement = points[:, None] - curve[None, :-1]
    fraction = (displacement * edges).sum(dim=-1) / edges.square().sum(
        dim=-1
    ).clamp_min(1e-20)
    closest = curve[None, :-1] + fraction.clamp(0, 1)[..., None] * edges
    return (points[:, None] - closest).square().sum(dim=-1).amin(dim=1)

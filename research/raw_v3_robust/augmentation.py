"""Transform analysis RGB and source-coordinate labels by the same homography.

These are training views, never output textures. Material-chart node order is
unchanged by camera transforms; axis reflections explicitly reflect both charts.
"""

import torch
from torch.nn import functional as F

from research.raw_v3_learning.data import reflect_batch


def transform_points(points, homographies):
    """Apply B×3×3 forward source transforms to B×2×H×W coordinates."""
    homogeneous = torch.cat((points, torch.ones_like(points[:, :1])), dim=1)
    transformed = torch.einsum("bij,bjhw->bihw", homographies, homogeneous)
    denominator = transformed[:, 2:3]
    if not torch.isfinite(transformed).all() or (denominator <= 0).any():
        raise ValueError("Nonfinite or nonpositive projective denominator")

    return transformed[:, :2] / denominator


def source_homographies(batch, *, device, dtype):
    """Sample orientation-preserving views, retaining the whole source frame.

    First rotate/perspectively tilt; then fit its corner bounding box into a
    randomly translated, independently scaled rectangle inside the canvas.
    Positive denominators and positive affine scales preserve handedness.
    """
    angle = (torch.rand(batch, device=device, dtype=dtype) - 0.5) * (torch.pi / 3.6)
    cosine, sine = angle.cos(), angle.sin()
    matrix = torch.eye(3, device=device, dtype=dtype).repeat(batch, 1, 1)
    matrix[:, 0, 0], matrix[:, 0, 1] = cosine, -sine
    matrix[:, 1, 0], matrix[:, 1, 1] = sine, cosine
    matrix[:, 2, :2] = 0.16 * (torch.rand(batch, 2, device=device, dtype=dtype) - 0.5)

    corners = matrix.new_tensor([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    corners = corners.T[None, :, :, None].expand(batch, -1, -1, -1)
    projected = transform_points(corners, matrix).squeeze(-1)
    low, high = projected.amin(dim=-1), projected.amax(dim=-1)
    center, half_size = (low + high) / 2, (high - low) / 2

    extent = 0.65 + 0.33 * torch.rand(batch, 2, device=device, dtype=dtype)
    offset = (2 * torch.rand_like(extent) - 1) * (1 - extent)
    fit = torch.eye(3, device=device, dtype=dtype).repeat(batch, 1, 1)
    scale = extent / half_size
    fit[:, 0, 0], fit[:, 1, 1] = scale[:, 0], scale[:, 1]
    fit[:, :2, 2] = offset - scale * center

    return fit @ matrix


def warp_images(images, homographies, background):
    """Inverse-warp with endpoint conventions and explicit fractional support."""
    batch, _, height, width = images.shape
    y = torch.linspace(-1, 1, height, device=images.device, dtype=images.dtype)
    x = torch.linspace(-1, 1, width, device=images.device, dtype=images.dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    canvas = torch.stack((xx, yy))[None].expand(batch, -1, -1, -1)
    inverse = torch.linalg.inv(homographies)

    # Outside the projected photograph, homogeneous denominators may change
    # sign. Such canvas positions have no source support, not valid RGB.
    homogeneous = torch.cat((canvas, torch.ones_like(canvas[:, :1])), dim=1)
    source = torch.einsum("bij,bjhw->bihw", inverse, homogeneous)
    denominator = source[:, 2:3]
    positive = denominator > 1e-6
    coordinates = source[:, :2] / denominator.clamp_min(1e-6)
    coordinates = torch.where(positive, coordinates, coordinates.new_tensor(2.0))
    grid = coordinates.permute(0, 2, 3, 1)

    sampled = F.grid_sample(images, grid, align_corners=True)
    support = F.grid_sample(torch.ones_like(images[:, :1]), grid, align_corners=True)

    return sampled + background * (1 - support), support


def augment(images, targets, teacher):
    """Return one camera/appearance view and its exact supervision transforms."""
    batch, device = len(images), images.device
    homographies = source_homographies(batch, device=device, dtype=images.dtype)
    unchanged = torch.rand(batch, device=device) < 0.25
    homographies[unchanged] = torch.eye(3, device=device, dtype=images.dtype)

    background = F.interpolate(
        torch.rand(batch, 3, 3, 3, device=device),
        size=images.shape[-2:],
        mode="bilinear",
        align_corners=True,
    )
    images, _ = warp_images(images, homographies, background)
    targets = transform_points(targets, homographies)
    teacher = transform_points(teacher, homographies)

    horizontal, vertical = torch.rand(2, batch, device=device) < 0.5
    images, targets = reflect_batch(images, targets, horizontal, vertical)
    _, teacher = reflect_batch(images, teacher, horizontal, vertical)

    shape = (batch, 1, 1, 1)
    contrast = 0.7 + 0.7 * torch.rand(shape, device=device)
    saturation = 1.5 * torch.rand(shape, device=device)
    brightness = 0.65 + 0.65 * torch.rand(shape, device=device)
    gamma = 0.65 + 0.85 * torch.rand(shape, device=device)
    mean = images.mean(dim=(-2, -1), keepdim=True)
    images = (images - mean) * contrast + mean
    grey = images.mean(dim=1, keepdim=True)
    images = grey + saturation * (images - grey)
    images = (images * brightness).clamp(0, 1).pow(gamma)

    noise_scale = 0.02 * torch.rand(shape, device=device)
    images = (images + noise_scale * torch.randn_like(images)).clamp(0, 1)

    return images, targets, teacher

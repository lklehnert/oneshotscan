"""Known exposure changes for learning light-field differences on real print."""

import math

import torch
from torch.nn import functional as F

from research.raw_v4_methods.intrinsic_model import (
    MAX_LOG_GAIN,
    masked_mean,
    srgb_linear,
)


def attenuation_fields(count, edge, *, generator, device):
    """Draw nonnegative step, gradient, crease and combined log-depth fields."""
    params = torch.rand((count, 10, 1, 1), generator=generator).to(device)
    index = torch.linspace(-1, 1, edge, device=device)
    y, x = torch.meshgrid(index, index, indexing="ij")
    angle = params[:, 0] * math.pi * 2
    along = x * angle.cos() + y * angle.sin()
    across = -x * angle.sin() + y * angle.cos()
    bend = (params[:, 1] - 0.5) * 0.30 * across.square()
    signed = along + bend + (params[:, 2] - 0.5) * 0.65

    softness = 0.004 + 0.11 * params[:, 3].square()
    step = torch.sigmoid(signed / softness) * (0.20 + 0.65 * params[:, 4])
    tilt = (along * 0.55 + across * 0.26 + 0.43).clamp(0, 1)
    gradient = tilt * (0.16 + 0.48 * params[:, 5])
    ridge = across + (params[:, 6] - 0.5) * 0.82 + 0.15 * along.square()
    width = 0.006 + 0.026 * params[:, 7]
    taper = torch.sigmoid((0.84 - (along + params[:, 8] - 0.5).abs()) * 16)
    crease = torch.exp(-0.5 * (ridge / width).square()) * taper
    crease *= 0.26 + 0.73 * params[:, 9]

    kinds = torch.randperm(count, generator=generator).to(device) % 4
    kinds = kinds[:, None, None]
    field = torch.where(kinds == 0, step, gradient)
    field = torch.where(kinds == 2, crease, field)
    field = torch.where(kinds == 3, 0.72 * (step + gradient + crease), field)
    return field[:, None]


def darken(image, log_depth):
    """Apply attenuation to linear radiance, not to gamma-encoded samples."""
    linear = srgb_linear(image) * torch.exp(-log_depth)
    return torch.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * linear.pow(1 / 2.4) - 0.055,
    ).clamp(0, 1)


def context_view(image, paper, field, *, exterior_only):
    """Same scene with a shared light shift or a nuisance change off the page."""
    view = darken(image, field)
    if not exterior_only:
        return view, field

    # Keep the page and a two-pixel collar bit-identical. A fake seam at the
    # mask boundary would be a shortcut for detecting the nuisance view.
    collar = F.max_pool2d(paper, kernel_size=5, stride=1, padding=2) > 0
    return torch.where(collar, image, view), torch.zeros_like(field)


def material_depth(paper, *, generator):
    """Draw finite print regions, independent of the known illumination field."""
    count, _, height, width = paper.shape
    y = torch.linspace(-1, 1, height, device=paper.device)[None, :, None]
    x = torch.linspace(-1, 1, width, device=paper.device)[None, None, :]
    params = torch.rand((count, 12, 1, 1), generator=generator).to(paper.device)

    # Pair nearby rectangles like columns in a layout, at diverse sizes and
    # orientations. The soft arm simulates a photo's tonal design inside them.
    angle = (params[:, 0] - 0.5) * 0.7
    u = x * angle.cos() + y * angle.sin() - (params[:, 1] - 0.5) * 0.65
    v = y * angle.cos() - x * angle.sin() - (params[:, 2] - 0.5) * 0.65
    wide = 0.32 + 0.28 * params[:, 3]
    tall = 0.25 + 0.37 * params[:, 4]
    gap = 0.035 + 0.045 * params[:, 5]
    bounds = (u.abs() < wide) & (v.abs() < tall)
    left = bounds & (u < -gap)
    right = bounds & (u > gap)
    top_to_bottom = ((v / tall + 1) * 0.5).clamp(0, 1)
    shaded = 0.12 + 0.76 * top_to_bottom.pow(0.5 + 1.8 * params[:, 6])
    tone = left * (0.20 + 0.68 * params[:, 7]) + right * shaded

    # Neutral designs must be represented, not only easy chromatic negatives.
    tinted = params[:, 8] > 0.5
    tint = 1 + tinted[:, None] * (params[:, 9:12] - 0.5) * 0.95
    interior = F.max_pool2d((paper <= 0).float(), 7, stride=1, padding=3) == 0
    return tone[:, None] * tint * interior


def material_view(image, depth):
    """Change reflectance at fixed light while keeping untouched pixels exact."""
    return torch.where(depth > 0, darken(image, depth), image)


def difference_error(base, relit, log_depth):
    """Avoid punishing the predictor for exceeding its contractual gain cap."""
    wanted = (base + log_depth).clamp(max=MAX_LOG_GAIN)
    return (relit - wanted).abs()


def differential_loss(base, relit, log_depth, photo, support):
    # Near-black pixels carry little recoverable camera information. Retain
    # supervision on unchanged paper so the head does not lift nearby ink.
    reliable = ((photo.mean(dim=1, keepdim=True) - 0.06) / 0.17).clamp(0, 1)
    error = difference_error(base.detach(), relit, log_depth)
    return masked_mean(error, support * reliable * (0.25 + log_depth))


def crossed_loss(printed, relit, both, light, material, photo, support):
    """Supervise both edges into the view with changed print *and* light.

    Balance overlap separately; a narrow crease on printed material should
    matter even when it occupies very little of the training crop.
    """
    light_error = difference_error(printed.detach(), both, light)
    material_error = (relit.detach() - both).abs()
    reliable = ((photo.mean(dim=1, keepdim=True) - 0.06) / 0.17).clamp(0, 1)
    observed = support * reliable
    changed_light = (light / 0.15).clamp(0, 1)
    changed_material = (material.mean(dim=1, keepdim=True) / 0.15).clamp(0, 1)

    overlap = observed * changed_light * changed_material
    full = masked_mean(light_error + material_error, observed)
    local = masked_mean(light_error + material_error, overlap)
    return 0.5 * full + 0.5 * local

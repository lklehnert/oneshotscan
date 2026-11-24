"""Known exposure changes for learning light-field differences on real print."""

import math

import torch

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

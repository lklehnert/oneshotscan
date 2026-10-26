"""Training-only alignment of observed RGB through labeled and predicted grids."""

import math

import torch
from torch.nn import functional as F

from oneshotscan.geometry.tensor_sampling import sample_tensor_field


DENSE_HW = (89, 61)
SCALES = (1, 2, 4)


def _dense_queries(grid, image_hw):
    dense = F.interpolate(grid, size=DENSE_HW, mode="bilinear", align_corners=True)
    unit = dense.flatten(2).transpose(1, 2)
    scale = unit.new_tensor((image_hw[1] - 1, image_hw[0] - 1))
    return unit, unit * scale


def grid_reprojection_loss(prepared, predicted_xy, target_xy):
    """Compare the same RGB pixels under two material-to-image coordinate maps.

    Coordinates use the corner warp's unit square. The target grid and target
    paper mask determine support, independently of the predicted coordinates.
    Clamped samples outside the image are still penalized by the separate
    supervised position loss. This objective has no inference-time component.
    """
    if (
        prepared.ndim != 4
        or prepared.shape[1] != 4
        or predicted_xy.ndim != 4
        or predicted_xy.shape[1] != 2
        or predicted_xy.shape != target_xy.shape
        or predicted_xy.shape[0] != prepared.shape[0]
        or min(*prepared.shape[-2:], *predicted_xy.shape[-2:]) < 4
    ):
        raise ValueError("Reprojection needs B4HW RGB/mask and matching B2hw grids")

    tensors = (prepared, predicted_xy, target_xy)

    if any(
        not tensor.is_floating_point()
        or tensor.device != prepared.device
        or tensor.dtype != prepared.dtype
        for tensor in tensors
    ):
        raise ValueError("Reprojection tensors need the same floating dtype and device")

    if not all(torch.isfinite(tensor).all() for tensor in tensors):
        raise ValueError("Reprojection tensors must be finite")

    image_hw = prepared.shape[-2:]
    rgb = prepared[:, :3].detach()
    mask = prepared[:, 3:4].detach()
    _, predicted_queries = _dense_queries(predicted_xy, image_hw)
    target_unit, target_queries = _dense_queries(target_xy.detach(), image_hw)
    inside = ((target_unit >= 0) & (target_unit <= 1)).all(dim=-1)
    target_support = sample_tensor_field(mask, target_queries, image_hw)[..., 0]
    selected = inside & (target_support >= 0.99)
    denominator = (3 * selected.sum()).clamp_min(1)
    total = predicted_xy.sum() * 0

    for scale in SCALES:
        field = rgb if scale == 1 else F.avg_pool2d(rgb, scale)
        predicted_rgb = sample_tensor_field(field, predicted_queries, image_hw)
        target_rgb = sample_tensor_field(field, target_queries, image_hw)
        error = F.smooth_l1_loss(predicted_rgb, target_rgb, beta=0.03, reduction="none")
        total = total + (error * selected[..., None]).sum() / denominator

    return total / len(SCALES)


def grid_training_loss(prediction, target_xy, target_shape, prepared, *, weight=0.0):
    """Retain the existing geometry objective when reprojection is disabled."""
    from oneshotscan.geometry.compact_grid import compact_grid_loss

    if not math.isfinite(weight) or weight < 0:
        raise ValueError("Reprojection weight must be finite and nonnegative")

    total, components = compact_grid_loss(prediction, target_xy, target_shape)

    if weight > 0:
        reprojection = grid_reprojection_loss(prepared, prediction[0], target_xy)
        total = total + weight * reprojection
        components["reprojection"] = float(reprojection.detach())

    return total, components

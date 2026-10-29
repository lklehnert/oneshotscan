"""Training-only consistency between backward maps and dense material labels."""

import math

import torch

from oneshotscan.geometry.latent_query import sample_latent_field


def validate_label_weights(line_weight, cycle_weight):
    weights = (line_weight, cycle_weight)

    if any(
        type(value) not in (int, float)
        or not math.isfinite(value)
        or not 0 <= value <= 100
        for value in weights
    ):
        raise ValueError("Label consistency weights must be finite and in [0, 100]")


def _inside(coordinates):
    return ((coordinates >= 0) & (coordinates <= 1)).all(dim=1)


def _sample(field, coordinates):
    batch, _, height, width = coordinates.shape
    queries = coordinates.flatten(2).transpose(1, 2).clamp(0, 1)
    values = sample_latent_field(field, queries)
    return values.transpose(1, 2).reshape(batch, field.shape[1], height, width)


def _masked_mean(values, valid):
    weights = valid.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1)


def _line_deviation(values, valid, *, dimension):
    """Measure within-line displacement where at least three points are supported."""
    weights = valid.to(values.dtype)
    counts = weights.sum(dim=dimension, keepdim=True)
    means = (values * weights).sum(dim=dimension, keepdim=True)
    means = means / counts.clamp_min(1)
    line_support = valid & (counts >= 3)
    return _masked_mean((values - means).abs(), line_support)


def label_cycle_losses(predicted_xy, target_xy, material_uv, label_support):
    """Compose predicted sampling coordinates with annotation forward UV maps.

    These annotations are training targets and never scanner inputs. Constant
    material rows and columns define straight paper-space lines even when their
    photographed paths bend or have corners. The loss samples the forward map
    at predicted source locations, preserving the annotation's resolved bends.

    Straightness alone leaves translation and scale ambiguous. The absolute
    cycle term and the existing all-node coordinate loss retain those anchors.
    Unsupported labels are excluded from label residuals. A support-escape term
    penalizes leaving regions supported at the target coordinates; the ordinary
    coordinate loss still supervises every node, including unsupported nodes.

    Residual units are normalized paper coordinates multiplied by 320. They are
    additional training losses, not native source-photo accuracy measurements.
    """
    if (
        predicted_xy.ndim != 4
        or predicted_xy.shape[1] != 2
        or min(predicted_xy.shape[-2:]) < 3
        or target_xy.shape != predicted_xy.shape
        or material_uv.ndim != 4
        or material_uv.shape[:2] != predicted_xy.shape[:2]
        or min(material_uv.shape[-2:]) < 2
        or label_support.shape != (material_uv.shape[0], 1, *material_uv.shape[-2:])
    ):
        raise ValueError(
            "Label consistency requires compatible XY, UV and support maps"
        )

    support = label_support.detach().to(predicted_xy.dtype).clamp(0, 1)
    labels = torch.where(support.bool(), material_uv.detach(), 0)
    target_xy = target_xy.detach()
    expected_support = _sample(support, target_xy)[:, 0]
    eligible = _inside(target_xy) & (expected_support >= 1 - 1e-6)

    recovered_uv = _sample(labels, predicted_xy)
    predicted_support = _sample(support, predicted_xy)[:, 0]
    valid = (
        eligible
        & _inside(predicted_xy.detach())
        & (predicted_support.detach() >= 1 - 1e-6)
    )
    height, width = predicted_xy.shape[-2:]
    rows, columns = torch.meshgrid(
        torch.linspace(
            0, 1, height, device=predicted_xy.device, dtype=predicted_xy.dtype
        ),
        torch.linspace(
            0, 1, width, device=predicted_xy.device, dtype=predicted_xy.dtype
        ),
        indexing="ij",
    )
    material = torch.stack((columns, rows))[None]

    cycle = _masked_mean((recovered_uv - material).abs().sum(1), valid) * 160
    horizontal = _line_deviation(recovered_uv[:, 1], valid, dimension=2)
    vertical = _line_deviation(recovered_uv[:, 0], valid, dimension=1)
    lines = (horizontal + vertical) * 160

    support_deficit = (1 - predicted_support).clamp_min(0)
    outside = (predicted_xy - predicted_xy.clamp(0, 1)).abs().sum(1)
    escape = _masked_mean(support_deficit + outside, eligible) * 320

    return {
        "label_cycle_paper320": cycle,
        "label_line_paper320": lines,
        "label_escape_paper320": escape,
        "label_eligible_fraction": eligible.to(predicted_xy.dtype).mean(),
        "label_supported_fraction": valid.to(predicted_xy.dtype).mean(),
    }

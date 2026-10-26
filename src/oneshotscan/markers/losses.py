"""Heatmap, subpixel, confidence-calibration, and neighbor-consistency losses."""

import torch
from torch import Tensor
from torch.nn import functional as F

from oneshotscan.markers.model import (
    DetectorConfig,
    decode_torch,
    indexed_offset_fields,
    sample_tensor_field,
)


def make_targets(
    xy: Tensor,
    visible: Tensor,
    config: DetectorConfig,
    *,
    neighbor_targets: Tensor | None = None,
    neighbor_mask: Tensor | None = None,
    pitch_xy: Tensor | None = None,
    pitch_vectors: Tensor | None = None,
    pitch_mask: Tensor | None = None,
) -> dict[str, Tensor]:
    if xy.ndim != 3 or xy.shape[1:] != (config.spec.count, 2):
        raise ValueError("Targets must have shape (batch, node_count, 2)")

    if visible.shape != xy.shape[:2]:
        raise ValueError("Visibility shape does not match coordinates")

    size = config.head_size
    safe_xy = torch.nan_to_num(xy)
    head_xy = (safe_xy + 0.5) / config.head_stride - 0.5
    center = torch.floor(head_xy + 0.5).long()
    inside = ((center >= 0) & (center < size)).all(dim=-1)
    visible = visible.bool() & inside & torch.isfinite(xy).all(dim=-1)
    center = center.clamp(0, size - 1)
    row, column = torch.meshgrid(
        torch.arange(size, device=xy.device, dtype=xy.dtype),
        torch.arange(size, device=xy.device, dtype=xy.dtype),
        indexing="ij",
    )
    delta_x = column - center[..., 0, None, None]
    delta_y = row - center[..., 1, None, None]
    heatmap = torch.exp(-0.5 * (delta_x**2 + delta_y**2))
    heatmap = heatmap * visible[..., None, None]
    offset = head_xy - center.to(xy.dtype)
    flat_index = center[..., 1] * size + center[..., 0]
    grid_xy = safe_xy.reshape(-1, config.rows, config.cols, 2)
    grid_visible = visible.reshape(-1, config.rows, config.cols)
    neighbors = torch.zeros((*xy.shape[:2], 4), dtype=xy.dtype, device=xy.device)
    endpoint_mask = torch.zeros((*xy.shape[:2], 2), dtype=torch.bool, device=xy.device)
    neighbor_grid = neighbors.reshape(-1, config.rows, config.cols, 4)
    mask_grid = endpoint_mask.reshape(-1, config.rows, config.cols, 2)
    neighbor_grid[:, :, :-1, :2] = grid_xy[:, :, 1:] - grid_xy[:, :, :-1]
    neighbor_grid[:, :-1, :, 2:] = grid_xy[:, 1:] - grid_xy[:, :-1]
    mask_grid[:, :, :-1, 0] = grid_visible[:, :, 1:] & grid_visible[:, :, :-1]
    mask_grid[:, :-1, :, 1] = grid_visible[:, 1:] & grid_visible[:, :-1]

    if config.topology_output != "global":
        if (
            neighbor_targets is None
            or neighbor_mask is None
            or neighbor_targets.shape != neighbors.shape
            or neighbor_mask.shape != endpoint_mask.shape
            or not torch.isfinite(neighbor_targets).all()
        ):
            raise ValueError(
                "Local pitch requires finite dense derivative targets and masks"
            )

        neighbors = neighbor_targets
        endpoint_mask = neighbor_mask.bool() & visible[..., None]
    elif neighbor_targets is not None or neighbor_mask is not None:
        raise ValueError("Dense derivative overrides require local-pitch topology")

    result = {
        "xy": safe_xy,
        "visible": visible,
        "heatmap": heatmap,
        "offset": offset,
        "flat_index": flat_index,
        "neighbors": neighbors / config.image_size,
        "neighbor_mask": endpoint_mask,
    }

    if config.topology_output == "dense-pitch":
        if (
            pitch_xy is None
            or pitch_vectors is None
            or pitch_mask is None
            or pitch_xy.ndim != 3
            or pitch_xy.shape[0] != xy.shape[0]
            or pitch_xy.shape[1] < 1
            or pitch_xy.shape[-1] != 2
            or pitch_vectors.shape != (*pitch_xy.shape[:2], 4)
            or pitch_mask.shape != (*pitch_xy.shape[:2], 2)
            or not torch.isfinite(pitch_vectors).all()
        ):
            raise ValueError(
                "Dense pitch requires point, derivative and support-mask targets"
            )

        pitch_inside = torch.isfinite(pitch_xy).all(dim=-1)
        pitch_inside &= ((pitch_xy >= 0) & (pitch_xy <= config.image_size - 1)).all(
            dim=-1
        )
        result["pitch_xy"] = torch.nan_to_num(pitch_xy)
        result["pitch_vectors"] = pitch_vectors / config.image_size
        result["pitch_mask"] = pitch_mask.bool() & pitch_inside[..., None]
    elif any(value is not None for value in (pitch_xy, pitch_vectors, pitch_mask)):
        raise ValueError("Dense field targets require dense-pitch topology")

    return result


def _soft_coordinates(
    heatmap: Tensor, offsets: Tensor, config: DetectorConfig
) -> Tensor:
    batch, count, height, width = heatmap.shape
    probability = torch.softmax(heatmap.reshape(batch, count, -1) / 0.5, dim=-1)
    row, column = torch.meshgrid(
        torch.arange(height, device=heatmap.device, dtype=heatmap.dtype),
        torch.arange(width, device=heatmap.device, dtype=heatmap.dtype),
        indexing="ij",
    )
    coordinate = torch.stack((column, row), dim=0).reshape(1, 1, 2, -1)
    coordinate = coordinate + indexed_offset_fields(offsets, count).reshape(
        batch, count, 2, -1
    )
    mean = torch.sum(coordinate * probability[:, :, None], dim=-1)
    return ((mean + 0.5) * config.head_stride - 0.5) / config.image_size


def detector_loss(
    output: tuple[Tensor, Tensor, Tensor, Tensor],
    target: dict[str, Tensor],
    config: DetectorConfig,
    *,
    confidence_tolerance_px: float = 4.0,
    peak_margin_weight: float = 0.0,
    confidence_scale_xy: Tensor | None = None,
) -> tuple[Tensor, dict[str, float]]:
    heatmap_logits, offsets, confidence_logits, auxiliary = output
    neighbors = auxiliary[..., :4]
    anchor_loss = heatmap_logits.sum() * 0.0

    if config.anchor_guidance:
        anchor_error = F.smooth_l1_loss(
            auxiliary[..., 4:],
            target["xy"] / config.image_size,
            beta=0.02,
            reduction="none",
        )
        anchor_mask = target["visible"].to(anchor_error.dtype)
        anchor_loss = (anchor_error * anchor_mask[..., None]).sum() / (
            2 * anchor_mask.sum().clamp_min(1)
        )

    probability = torch.sigmoid(heatmap_logits).clamp(1e-5, 1.0 - 1e-5)
    expected = target["heatmap"]
    positive = expected == 1.0
    negative = expected < 1.0
    negative_weight = (1.0 - expected) ** 4
    positive_loss = -torch.log(probability) * (1.0 - probability) ** 2 * positive
    negative_loss = (
        -torch.log1p(-probability) * probability**2 * negative_weight * negative
    )
    positive_count = target["visible"].sum().clamp_min(1)
    heatmap_loss = (positive_loss.sum() + negative_loss.sum()) / positive_count
    batch, count, height, width = heatmap_logits.shape
    index = target["flat_index"][:, :, None, None].expand(-1, -1, 2, 1)
    selected_offset = torch.gather(
        indexed_offset_fields(offsets, count).reshape(batch, count, 2, height * width),
        -1,
        index,
    ).squeeze(-1)
    visible_weight = target["visible"].to(heatmap_logits.dtype)
    offset_error = F.smooth_l1_loss(selected_offset, target["offset"], reduction="none")
    offset_loss = (offset_error * visible_weight[..., None]).sum() / (
        2 * positive_count
    )

    with torch.no_grad():
        decoded = decode_torch(output, config)
        difference = decoded["xy"] - target["xy"]

        if confidence_scale_xy is not None:
            if (
                confidence_scale_xy.shape != (batch, 2)
                or not torch.isfinite(confidence_scale_xy).all()
                or torch.any(confidence_scale_xy <= 0)
            ):
                raise ValueError(
                    "Confidence scaling requires positive finite batch xy factors"
                )

            difference = difference * confidence_scale_xy[:, None, :]

        error = torch.linalg.vector_norm(difference, dim=-1)
        confidence_target = (target["visible"] & (error <= confidence_tolerance_px)).to(
            confidence_logits.dtype
        )

    if config.confidence_output == "probability":
        confidence_probability = confidence_logits.clamp(1e-6, 1.0 - 1e-6)
        confidence_loss = F.binary_cross_entropy(
            confidence_probability, confidence_target
        )
    else:
        confidence_probability = torch.sigmoid(confidence_logits)
        confidence_loss = F.binary_cross_entropy_with_logits(
            confidence_logits, confidence_target
        )

    brier = torch.mean((confidence_probability - confidence_target) ** 2)
    margin_loss = heatmap_logits.sum() * 0.0

    if peak_margin_weight > 0:
        flat = heatmap_logits.flatten(2)
        positive_index = target["flat_index"].unsqueeze(-1)
        positive_score = torch.gather(flat, -1, positive_index).squeeze(-1)
        negative = flat.scatter(-1, positive_index, -torch.inf).amax(dim=-1)
        margin = F.softplus(negative + 1.0 - positive_score)
        margin_loss = (margin * visible_weight).sum() / positive_count

    topology_loss = heatmap_logits.sum() * 0.0
    consistency_loss = topology_loss

    if config.use_topology:
        if config.topology_output == "dense-pitch":
            predicted_vectors = sample_tensor_field(
                auxiliary, target["pitch_xy"], (config.image_size, config.image_size)
            )
            expected_vectors = target["pitch_vectors"]
            mask = target["pitch_mask"].repeat_interleave(2, dim=-1).to(auxiliary.dtype)
        else:
            predicted_vectors = neighbors
            expected_vectors = target["neighbors"]
            mask = (
                target["neighbor_mask"].repeat_interleave(2, dim=-1).to(neighbors.dtype)
            )

        denominator = mask.sum().clamp_min(1.0)
        neighbor_error = F.smooth_l1_loss(
            predicted_vectors, expected_vectors, beta=0.02, reduction="none"
        )
        topology_loss = (neighbor_error * mask).sum() / denominator

        # Coarse endpoint differences are secants, not local derivatives.
        # Keep that consistency objective only for the original global head.
        if config.topology_output == "global":
            soft_xy = _soft_coordinates(heatmap_logits, offsets, config)
            grid_xy = soft_xy.reshape(-1, config.rows, config.cols, 2)
            predicted_neighbors = torch.zeros_like(neighbors).reshape(
                -1, config.rows, config.cols, 4
            )
            predicted_neighbors[:, :, :-1, :2] = grid_xy[:, :, 1:] - grid_xy[:, :, :-1]
            predicted_neighbors[:, :-1, :, 2:] = grid_xy[:, 1:] - grid_xy[:, :-1]
            consistency = F.smooth_l1_loss(
                predicted_neighbors.reshape_as(neighbors),
                neighbors,
                beta=0.02,
                reduction="none",
            )
            consistency_loss = (consistency * mask).sum() / denominator

    total = (
        heatmap_loss
        + peak_margin_weight * margin_loss
        + 5.0 * anchor_loss
        + (offset_loss if config.use_offsets else 0.0)
        + 0.2 * confidence_loss
        + 0.1 * brier
        + 2.0 * topology_loss
        + 0.5 * consistency_loss
    )
    components = {
        "total": float(total.detach()),
        "heatmap": float(heatmap_loss.detach()),
        "peak_margin": float(margin_loss.detach()),
        "global_anchor": float(anchor_loss.detach()),
        "subpixel": float(offset_loss.detach()),
        "confidence_bce": float(confidence_loss.detach()),
        "brier": float(brier.detach()),
        "topology": float(topology_loss.detach()),
        "neighbor_consistency": float(consistency_loss.detach()),
    }
    return total, components

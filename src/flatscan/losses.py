"""Heatmap, subpixel, confidence-calibration, and neighbor-consistency losses."""

import torch
from torch import Tensor
from torch.nn import functional as F

from flatscan.model import DetectorConfig, decode_torch


def make_targets(
    xy: Tensor, visible: Tensor, config: DetectorConfig
) -> dict[str, Tensor]:
    if xy.ndim != 3 or xy.shape[1:] != (config.spec.count, 2):
        raise ValueError("Targets must have shape (batch, node_count, 2)")

    if visible.shape != xy.shape[:2]:
        raise ValueError("Visibility shape does not match coordinates")

    size = config.head_size
    safe_xy = torch.nan_to_num(xy)
    head_xy = (safe_xy + 0.5) / 8.0 - 0.5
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
    neighbor_mask = torch.zeros((*xy.shape[:2], 2), dtype=torch.bool, device=xy.device)
    neighbor_grid = neighbors.reshape(-1, config.rows, config.cols, 4)
    mask_grid = neighbor_mask.reshape(-1, config.rows, config.cols, 2)
    neighbor_grid[:, :, :-1, :2] = grid_xy[:, :, 1:] - grid_xy[:, :, :-1]
    neighbor_grid[:, :-1, :, 2:] = grid_xy[:, 1:] - grid_xy[:, :-1]
    mask_grid[:, :, :-1, 0] = grid_visible[:, :, 1:] & grid_visible[:, :, :-1]
    mask_grid[:, :-1, :, 1] = grid_visible[:, 1:] & grid_visible[:, :-1]
    return {
        "xy": safe_xy,
        "visible": visible,
        "heatmap": heatmap,
        "offset": offset,
        "flat_index": flat_index,
        "neighbors": neighbors / config.image_size,
        "neighbor_mask": neighbor_mask,
    }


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
    coordinate = coordinate + offsets.reshape(batch, count, 2, -1)
    mean = torch.sum(coordinate * probability[:, :, None], dim=-1)
    return ((mean + 0.5) * 8.0 - 0.5) / config.image_size


def detector_loss(
    output: tuple[Tensor, Tensor, Tensor, Tensor],
    target: dict[str, Tensor],
    config: DetectorConfig,
    *,
    confidence_tolerance_px: float = 4.0,
) -> tuple[Tensor, dict[str, float]]:
    heatmap_logits, offsets, confidence_logits, neighbors = output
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
        offsets.reshape(batch, count, 2, height * width), -1, index
    ).squeeze(-1)
    visible_weight = target["visible"].to(heatmap_logits.dtype)
    offset_error = F.smooth_l1_loss(selected_offset, target["offset"], reduction="none")
    offset_loss = (offset_error * visible_weight[..., None]).sum() / (
        2 * positive_count
    )

    with torch.no_grad():
        decoded = decode_torch(output, config)
        error = torch.linalg.vector_norm(decoded["xy"] - target["xy"], dim=-1)
        confidence_target = (target["visible"] & (error <= confidence_tolerance_px)).to(
            confidence_logits.dtype
        )

    confidence_loss = F.binary_cross_entropy_with_logits(
        confidence_logits, confidence_target
    )
    brier = torch.mean((torch.sigmoid(confidence_logits) - confidence_target) ** 2)
    topology_loss = heatmap_logits.sum() * 0.0
    consistency_loss = topology_loss

    if config.use_topology:
        mask = target["neighbor_mask"].repeat_interleave(2, dim=-1).to(neighbors.dtype)
        denominator = mask.sum().clamp_min(1.0)
        neighbor_error = F.smooth_l1_loss(
            neighbors, target["neighbors"], beta=0.02, reduction="none"
        )
        topology_loss = (neighbor_error * mask).sum() / denominator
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
        + (offset_loss if config.use_offsets else 0.0)
        + 0.2 * confidence_loss
        + 0.1 * brier
        + 2.0 * topology_loss
        + 0.5 * consistency_loss
    )
    components = {
        "total": float(total.detach()),
        "heatmap": float(heatmap_loss.detach()),
        "subpixel": float(offset_loss.detach()),
        "confidence_bce": float(confidence_loss.detach()),
        "brier": float(brier.detach()),
        "topology": float(topology_loss.detach()),
        "neighbor_consistency": float(consistency_loss.detach()),
    }
    return total, components

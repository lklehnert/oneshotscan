"""From-scratch geometry prediction on an irregular source-image graph.

The model has no convolutional image encoder, paper-coordinate queries or old
geometry checkpoint. RGB patches and region moments initialize source nodes;
learned local messages and image-plane pooled context update their features.
"""

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class SourceGraphConfig:
    image_edge: int = 512
    region_size: int = 10
    channels: int = 128
    blocks: int = 6
    patch_size: int = 8
    neighbor_count: int = 12
    context_grid: int = 4

    def __post_init__(self):
        fields = asdict(self)

        if any(type(value) is not int or value < 1 for value in fields.values()):
            raise ValueError("Source-graph dimensions must be positive integers")

        if self.image_edge < 32 or self.region_size < 3 or self.neighbor_count < 4:
            raise ValueError("The source image, regions or graph are too small")

    def to_dict(self):
        return asdict(self)


def patch_samples(image, points, patch_size):
    """Sample fixed RGB features with the same half-pixel frame as the graph."""
    offsets = torch.arange(patch_size, dtype=image.dtype, device=image.device)
    offsets = offsets - (patch_size - 1) / 2
    vertical, horizontal = torch.meshgrid(offsets, offsets, indexing="ij")
    offsets = torch.stack((horizontal, vertical), dim=-1).reshape(-1, 2)
    offsets = offsets / image.new_tensor([image.shape[-1], image.shape[-2]])
    grid = points[:, :, None] + offsets
    sampled = F.grid_sample(
        image,
        2 * grid - 1,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    return sampled.permute(0, 2, 1, 3).flatten(start_dim=2)


def context_weights(points, mask, size):
    positions = torch.linspace(0, 1, size, dtype=points.dtype, device=points.device)
    vertical, horizontal = torch.meshgrid(positions, positions, indexing="ij")
    anchors = torch.stack((horizontal, vertical), dim=-1).reshape(-1, 2)
    distances = (points[:, :, None] - anchors).abs()
    weights = (1 - distances * max(1, size - 1)).clamp_min(0).prod(dim=-1)
    return weights * mask[:, :, None]


class RegionMessageBlock(nn.Module):
    def __init__(self, channels, context_nodes):
        super().__init__()
        self.normalization = nn.LayerNorm(channels)
        self.edge_gate = nn.Sequential(
            nn.Linear(6, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )
        self.neighbor_projection = nn.Linear(channels, channels, bias=False)
        self.global_projection = nn.Sequential(
            nn.Linear(context_nodes * channels, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )
        self.update = nn.Sequential(
            nn.Linear(channels * 4, channels * 2),
            nn.GELU(),
            nn.Linear(channels * 2, channels),
        )

    def forward(self, features, edge_features, neighbors, weights, mask):
        normalized = self.normalization(features)
        batch = torch.arange(features.shape[0], device=features.device)[:, None, None]
        adjacent = normalized[batch, neighbors]
        adjacent_mask = mask[batch, neighbors]
        gate = self.edge_gate(edge_features).squeeze(-1) * adjacent_mask
        messages = self.neighbor_projection(adjacent - normalized[:, :, None])
        local = (messages * gate[:, :, :, None]).sum(dim=2)
        local = local / gate.sum(dim=2, keepdim=True).clamp_min(1e-6)
        mass = weights.sum(dim=1).clamp_min(1e-6)
        pooled = weights.transpose(1, 2) @ normalized
        pooled = pooled / mass[:, :, None]
        context = weights @ pooled
        global_features = self.global_projection(pooled.flatten(start_dim=1))
        global_features = global_features[:, None].expand_as(features)
        update = self.update(
            torch.cat((normalized, local, context, global_features), dim=-1)
        )
        return (features + update) * mask[:, :, None]


class SourceGraphGeometry(nn.Module):
    def __init__(self, config=SourceGraphConfig()):
        super().__init__()
        self.config = config
        input_channels = 3 * config.patch_size**2 + 7 + 2 + 12
        self.node_encoder = nn.Sequential(
            nn.Linear(input_channels, config.channels),
            nn.GELU(),
            nn.Linear(config.channels, config.channels),
        )
        self.blocks = nn.ModuleList(
            RegionMessageBlock(config.channels, config.context_grid**2)
            for _ in range(config.blocks)
        )
        self.final_normalization = nn.LayerNorm(config.channels)
        self.uv_head = nn.Linear(config.channels, 2)
        self.foreground_head = nn.Linear(config.channels, 1)
        self.aspect_head = nn.Sequential(
            nn.Linear(config.channels * config.context_grid**2, config.channels),
            nn.GELU(),
            nn.Linear(config.channels, 1),
        )
        nn.init.zeros_(self.uv_head.weight)
        nn.init.zeros_(self.uv_head.bias)
        nn.init.zeros_(self.aspect_head[-1].weight)
        nn.init.zeros_(self.aspect_head[-1].bias)

    def forward(self, image, points, attributes, neighbors, node_mask):
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("Batched RGB images are required")

        if (
            points.ndim != 3
            or points.shape[-1] != 2
            or attributes.shape != (*points.shape[:2], 7)
            or neighbors.shape != (*points.shape[:2], self.config.neighbor_count)
            or node_mask.shape != points.shape[:2]
        ):
            raise ValueError(
                "Graph positions, region moments and neighborhoods disagree"
            )

        with torch.no_grad():
            patches = patch_samples(image, points, self.config.patch_size)
            frequencies = points.new_tensor([1, 2, 4]) * (2 * math.pi)
            phase = points[:, :, :, None] * frequencies
            position_features = torch.cat(
                (
                    points,
                    phase.sin().flatten(start_dim=2),
                    phase.cos().flatten(start_dim=2),
                ),
                dim=-1,
            )
            weights = context_weights(points, node_mask, self.config.context_grid)
            batch = torch.arange(points.shape[0], device=points.device)[:, None, None]
            delta = points[batch, neighbors] - points[:, :, None]
            color_delta = attributes[batch, neighbors, :3] - attributes[:, :, None, :3]
            distance = delta.square().sum(dim=-1, keepdim=True).sqrt()
            edge_features = torch.cat((delta, distance, color_delta), dim=-1)
            inputs = torch.cat((2 * patches - 1, position_features, attributes), dim=-1)

        features = self.node_encoder(inputs) * node_mask[:, :, None]

        for block in self.blocks:
            features = block(features, edge_features, neighbors, weights, node_mask)

        features = self.final_normalization(features) * node_mask[:, :, None]
        mass = weights.sum(dim=1).clamp_min(1e-6)
        pooled = (weights.transpose(1, 2) @ features) / mass[:, :, None]
        uv = points + self.uv_head(features)
        foreground = self.foreground_head(features).squeeze(-1)
        aspect = self.aspect_head(pooled.flatten(start_dim=1)).squeeze(-1)
        return {"uv": uv, "foreground_logits": foreground, "log_aspect": aspect}


def source_graph_loss(prediction, labels, foreground, node_mask, log_aspect):
    """UV residuals are material-coordinate errors, not native mapping pixels."""
    valid = node_mask.to(labels.dtype)
    weights = valid * (0.05 + 0.95 * foreground.to(labels.dtype))
    difference = prediction["uv"] - labels
    residual = torch.sqrt(difference.square().sum(dim=-1) + 1e-10)
    forward = (residual * weights).sum() / weights.sum().clamp_min(1)
    classification = F.binary_cross_entropy_with_logits(
        prediction["foreground_logits"], foreground.to(labels.dtype), reduction="none"
    )
    classification = (classification * valid).sum() / valid.sum().clamp_min(1)
    aspect = (prediction["log_aspect"] - log_aspect).abs().mean()
    loss = 640 * forward + 0.5 * classification + 20 * aspect
    terms = {
        "forward_material_uv_l2": forward,
        "foreground_bce": classification,
        "absolute_log_aspect": aspect,
    }
    return loss, terms

"""Spatial recurrent sampling maps with learned convex residual upsampling."""

from dataclasses import asdict, dataclass
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from oneshotscan.geometry.dense_map import MapBlock
from oneshotscan.geometry.latent_query import sample_latent_field


@dataclass(frozen=True)
class ProgressiveMapConfig:
    input_size: int = 512
    grid_rows: int = 177
    grid_cols: int = 121
    base_channels: int = 32
    hidden_channels: int = 96
    iterations: int = 12
    maximum_step: float = 0.05

    def __post_init__(self):
        dimensions = (
            self.input_size,
            self.grid_rows,
            self.grid_cols,
            self.base_channels,
            self.hidden_channels,
            self.iterations,
        )

        if (
            any(type(value) is not int for value in dimensions)
            or not 128 <= self.input_size <= 1024
            or self.input_size % 32
            or not 3 <= self.grid_rows <= 257
            or not 3 <= self.grid_cols <= 257
            or self.base_channels not in {16, 24, 32, 48}
            or self.hidden_channels not in {32, 64, 96, 128}
            or not 2 <= self.iterations <= 16
            or type(self.maximum_step) not in {float, int}
            or not math.isfinite(self.maximum_step)
            or not 0 < self.maximum_step <= 0.25
        ):
            raise ValueError("Invalid spatial progressive mapping configuration")

    @property
    def grid_hw(self):
        return self.grid_rows, self.grid_cols


def unit_grid(height, width):
    row, column = torch.meshgrid(
        torch.linspace(0, 1, height), torch.linspace(0, 1, width), indexing="ij"
    )
    return torch.stack((column, row))[None]


def convex_upsample_residual(residual, logits, *, factor=8):
    """Blend 3 by 3 residual neighborhoods without averaging identity positions.

    Replicated neighbors preserve constant translations at the border. Adding
    the high-resolution identity coordinates after upsampling avoids contracting
    page corners even when all nine initial weights are equal.
    """
    batch, channels, height, width = residual.shape

    if (
        type(factor) is not int
        or not 1 <= factor <= 8
        or logits.shape != (batch, 9 * factor * factor, height, width)
    ):
        raise ValueError("Convex upsampling needs nine weights per output location")

    weights = logits.reshape(batch, 1, 9, factor, factor, height, width).softmax(2)
    neighbors = F.unfold(F.pad(residual, (1, 1, 1, 1), mode="replicate"), 3)
    neighbors = neighbors.reshape(batch, channels, 9, 1, 1, height, width)
    fine = (weights * neighbors).sum(2)
    return fine.permute(0, 1, 4, 2, 5, 3).reshape(
        batch, channels, factor * height, factor * width
    )


def sample_convex_residual(residual, logits, queries, *, factor=8):
    """Evaluate convex upsampling at queries without building a full RGB-size map.

    This is exactly bilinear sampling of ``convex_upsample_residual``. Gathering
    the four fine-pixel neighborhoods keeps memory proportional to the number
    of geometric queries, including during all intermediate supervised updates.
    """
    batch, channels, height, width = residual.shape

    if (
        type(factor) is not int
        or not 1 <= factor <= 8
        or logits.shape != (batch, 9 * factor * factor, height, width)
        or queries.ndim != 3
        or queries.shape[0] not in {1, batch}
        or queries.shape[-1] != 2
    ):
        raise ValueError("Sparse convex sampling needs compatible fields and queries")

    queries = queries.expand(batch, -1, -1)
    pixels = queries * queries.new_tensor([factor * width - 1, factor * height - 1])
    lower = pixels.floor().long()
    fraction = pixels - lower.to(pixels.dtype)
    neighbors = F.unfold(F.pad(residual, (1, 1, 1, 1), mode="replicate"), 3)
    neighbors = neighbors.reshape(batch, channels, 9, height * width)
    flat_logits = logits.reshape(batch, 9, -1)
    sampled = residual.new_zeros(batch, channels, queries.shape[1])

    for horizontal in (0, 1):
        column = (lower[..., 0] + horizontal).clamp(0, factor * width - 1)
        weight_x = fraction[..., 0] if horizontal else 1 - fraction[..., 0]

        for vertical in (0, 1):
            row = (lower[..., 1] + vertical).clamp(0, factor * height - 1)
            weight_y = fraction[..., 1] if vertical else 1 - fraction[..., 1]
            coarse_index = (row // factor) * width + column // factor
            phase_index = (row % factor) * factor + column % factor
            weight_index = phase_index * height * width + coarse_index
            weights = flat_logits.gather(2, weight_index[:, None].expand(-1, 9, -1))
            weights = weights.softmax(1)
            locations = coarse_index[:, None, None].expand(-1, channels, 9, -1)
            values = (neighbors.gather(3, locations) * weights[:, None]).sum(2)
            sampled = sampled + values * (weight_x * weight_y)[:, None]

    return sampled.transpose(1, 2)


class SpatialConvGRU(nn.Module):
    def __init__(self, hidden_channels, input_channels):
        super().__init__()
        joined_channels = hidden_channels + input_channels
        self.update_gate = nn.Conv2d(joined_channels, hidden_channels, 3, padding=1)
        self.reset_gate = nn.Conv2d(joined_channels, hidden_channels, 3, padding=1)
        self.candidate = nn.Conv2d(joined_channels, hidden_channels, 3, padding=1)

    def forward(self, hidden, inputs):
        joined = torch.cat((hidden, inputs), dim=1)
        update = torch.sigmoid(self.update_gate(joined))
        reset = torch.sigmoid(self.reset_gate(joined))
        candidate = torch.tanh(
            self.candidate(torch.cat((reset * hidden, inputs), dim=1))
        )
        return (1 - update) * hidden + update * candidate


class ProgressiveMap(nn.Module):
    """Refine a spatial displacement field by repeatedly warping RGB features.

    Feature planes and recurrent state retain their spatial dimensions. The
    encoder runs once; each update sees the current source-aligned features,
    coordinates and a static spatial context. There is no pretrained coarse
    mapper or pooled image vector. Supervision is applied to every update.
    """

    def __init__(self, config=ProgressiveMapConfig()):
        super().__init__()
        self.config = config
        base = config.base_channels
        feature_channels = 4 * base
        hidden = config.hidden_channels
        side = config.input_size // 8
        self.encoder = nn.Sequential(
            nn.PixelUnshuffle(2),
            MapBlock(16, base),
            MapBlock(base, 2 * base, stride=2),
            MapBlock(2 * base, feature_channels, stride=2),
            MapBlock(feature_channels, feature_channels, dilation=2),
            MapBlock(feature_channels, feature_channels, dilation=4),
            MapBlock(feature_channels, feature_channels, dilation=8),
            MapBlock(feature_channels, feature_channels, dilation=16),
        )
        self.spatial_context = nn.Sequential(
            MapBlock(feature_channels, 2 * hidden),
            nn.Conv2d(2 * hidden, 2 * hidden, 3, padding=1),
        )
        self.motion = MapBlock(feature_channels + 4 + 5 + 2 + 1, hidden)
        self.recurrent = SpatialConvGRU(hidden, 2 * hidden)
        self.delta = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, 5, 3, padding=1),
        )
        self.upsampling = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, 9 * 8 * 8, 1),
        )
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)
        nn.init.zeros_(self.upsampling[-1].weight)
        nn.init.zeros_(self.upsampling[-1].bias)
        self.register_buffer("coarse_identity", unit_grid(side, side), persistent=False)
        self.register_buffer("material", unit_grid(*config.grid_hw))
        self.register_buffer(
            "update_scale",
            torch.tensor([config.maximum_step] * 2 + [0.1] * 3).view(1, 5, 1, 1),
            persistent=False,
        )

    def describe_mapping(self):
        return {
            "architecture": "spatial progressive recurrent displacement map",
            "refinement_iterations": self.config.iterations,
            "rgb_encoder_evaluations": 1,
            "coordinate_query_model_used": False,
            "global_image_vector_used": False,
            "frozen_coarse_model_used": False,
            "annotation_inputs_used": False,
            "spatial_hidden_channels": self.config.hidden_channels,
            "feature_stride": 8,
            "feature_warping_each_iteration": True,
            "upsampling": "learned convex 3x3 residual blending at stride 8",
            "gradient_coordinates_between_iterations": "detached; each stage supervised",
        }

    def _refine(self, source, static, hidden, residual):
        coordinates = self.coarse_identity + residual[:, :2]
        in_source = ((coordinates >= 0) & (coordinates <= 1)).all(1, keepdim=True)
        queries = coordinates.flatten(2).transpose(1, 2).clamp(0, 1)
        warped = sample_latent_field(source, queries).transpose(1, 2)
        warped = warped.reshape(source.shape[0], source.shape[1], *source.shape[-2:])
        motion = self.motion(
            torch.cat(
                (warped, residual, coordinates, in_source.to(source.dtype)), dim=1
            )
        )
        hidden = self.recurrent(hidden, torch.cat((static, motion), dim=1))
        residual = residual + self.update_scale * torch.tanh(self.delta(hidden))
        return hidden, residual

    def _refine_and_sample(self, source, static, hidden, residual):
        hidden, residual = self._refine(source, static, hidden, residual)
        material_queries = self.material.flatten(2).transpose(1, 2)
        sampled = sample_convex_residual(
            residual, self.upsampling(hidden), material_queries
        )
        sampled = sampled.transpose(1, 2).reshape(
            source.shape[0], 5, *self.config.grid_hw
        )
        field = torch.cat(
            (self.material + sampled[:, :2], torch.tanh(sampled[:, 2:])), dim=1
        )
        return hidden, residual, field

    def _iterate(self, rgb, mask, *, collect_stages):
        if (
            rgb.ndim != 4
            or rgb.shape[1:] != (3, self.config.input_size, self.config.input_size)
            or mask.shape != (rgb.shape[0], 1, *rgb.shape[-2:])
        ):
            raise ValueError("Progressive maps require configured RGB and B1HW mask")

        mask = (mask > 0.5).to(rgb.dtype)
        inputs = torch.cat((rgb * mask, mask), dim=1)
        features = self.encoder(inputs)
        context = self.spatial_context(features)
        hidden, static = context.chunk(2, dim=1)
        hidden = torch.tanh(hidden)
        static = F.silu(static)
        source = torch.cat((features, F.avg_pool2d(inputs, 8)), dim=1)
        residual = rgb.new_zeros(rgb.shape[0], 5, *features.shape[-2:])
        stages = []

        for iteration in range(self.config.iterations):
            residual = residual.detach()
            if collect_stages or iteration == self.config.iterations - 1:
                if self.training and torch.is_grad_enabled():
                    hidden, residual, field = checkpoint(
                        self._refine_and_sample,
                        source,
                        static,
                        hidden,
                        residual,
                        use_reentrant=False,
                    )
                else:
                    hidden, residual, field = self._refine_and_sample(
                        source, static, hidden, residual
                    )

                stages.append(field)
            else:
                hidden, residual = self._refine(source, static, hidden, residual)

        return stages

    def training_predictions(self, rgb, mask):
        return self._iterate(rgb, mask, collect_stages=True)

    def forward(self, rgb, mask):
        field = self._iterate(rgb, mask, collect_stages=False)[-1]
        return field[:, :2], field[:, 2:]


def save_progressive_checkpoint(path, model, metadata):
    torch.save(
        {
            "format": "oneshotscan-progressive-map-v1",
            "config": asdict(model.config),
            "state_dict": model.state_dict(),
            "metadata": metadata,
        },
        Path(path),
    )


def load_progressive_payload(payload):
    model = ProgressiveMap(ProgressiveMapConfig(**payload["config"]))
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model, payload.get("metadata", {})

"""Decode paper coordinates from spatial image memory and aligned image details."""

from dataclasses import dataclass

import torch
from torch import nn

from oneshotscan.geometry.dense_map import DenseMapConfig, MapBlock
from oneshotscan.geometry.latent_query import sample_latent_field
from oneshotscan.geometry.spatial_attention import SpatialAttentionBlock


@dataclass(frozen=True)
class PaperAttentionConfig(DenseMapConfig):
    attention_layers: int = 4
    attention_position: str = "xy"
    coordinate_channels: bool = True
    refinement_levels: int = 3

    def __post_init__(self):
        super().__post_init__()

        if (
            self.attention_layers < 1
            or type(self.refinement_levels) is not int
            or not 1 <= self.refinement_levels <= 4
        ):
            raise ValueError("Paper attention requires attention and 1–4 refinements")


def unit_coordinates(height, width):
    row, column = torch.meshgrid(
        torch.linspace(0, 1, height),
        torch.linspace(0, 1, width),
        indexing="ij",
    )
    return torch.stack((column, row))[None]


def sample_image_features(features, image_xy):
    """Sample features at predicted source locations with border replication.

    Only feature lookup coordinates are clamped. The predicted geometry remains
    unconstrained, so invalid locations remain visible to supervision and guards.
    Manual gathers retain deterministic CUDA gradients for repeatable trials.
    """
    batch, _, height, width = image_xy.shape
    queries = image_xy.clamp(0, 1).flatten(2).transpose(1, 2)
    sampled = sample_latent_field(features, queries)
    return sampled.transpose(1, 2).reshape(batch, features.shape[1], height, width)


def evaluate_paper_field(field, material):
    batch = field.shape[0]
    locations = material.flatten(2).transpose(1, 2)
    evaluated = sample_latent_field(field, locations)
    return evaluated.transpose(1, 2).reshape(
        batch, field.shape[1], *material.shape[-2:]
    )


class PaperCrossAttention(nn.Module):
    """Let every paper token read every retained spatial image token."""

    def __init__(self, channels, *, heads=4):
        super().__init__()
        self.heads = heads
        self.scale = (channels // heads) ** -0.5
        self.query_norm = nn.LayerNorm(channels)
        self.memory_norm = nn.LayerNorm(channels)
        self.query = nn.Linear(channels, channels)
        self.key_value = nn.Linear(channels, 2 * channels)
        self.projection = nn.Linear(channels, channels)
        self.feedforward_norm = nn.LayerNorm(channels)
        self.feedforward = nn.Sequential(
            nn.Linear(channels, 4 * channels),
            nn.GELU(),
            nn.Linear(4 * channels, channels),
        )

    def forward(self, tokens, memory, paper_position, image_position):
        batch, count, channels = tokens.shape
        queries = self.query(self.query_norm(tokens) + paper_position)
        normalized_memory = self.memory_norm(memory)

        if image_position is not None:
            normalized_memory = normalized_memory + image_position

        query = queries.reshape(batch, count, self.heads, -1).transpose(1, 2)
        key, value = (
            self.key_value(normalized_memory)
            .reshape(batch, memory.shape[1], 2, self.heads, -1)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        probabilities = ((query @ key.transpose(-2, -1)) * self.scale).softmax(-1)
        context = (
            (probabilities @ value).transpose(1, 2).reshape(batch, count, channels)
        )
        tokens = tokens + self.projection(context)
        return tokens + self.feedforward(self.feedforward_norm(tokens))


class AlignedPaperRefinement(nn.Module):
    def __init__(self, input_channels, output_channels, height, width, step_limit):
        super().__init__()
        self.step_limit = step_limit
        self.upsample = nn.Sequential(
            nn.Conv2d(input_channels, 4 * output_channels, 1), nn.PixelShuffle(2)
        )
        self.fuse = MapBlock(2 * output_channels + 7, output_channels)
        self.update = nn.Conv2d(output_channels, 5, 3, padding=1)
        nn.init.zeros_(self.update.weight)
        nn.init.zeros_(self.update.bias)
        self.register_buffer(
            "material", unit_coordinates(height, width), persistent=False
        )

    def forward(self, paper_features, geometry, image_features):
        upsampled = self.upsample(paper_features)
        geometry = evaluate_paper_field(geometry, self.material)
        aligned_image = sample_image_features(image_features, geometry[:, :2])
        material = self.material.expand(geometry.shape[0], -1, -1, -1)
        fused = self.fuse(
            torch.cat((upsampled, aligned_image, geometry, material), dim=1)
        )
        residual = torch.tanh(self.update(fused))
        geometry = geometry + self.step_limit * residual
        return fused, geometry


class PaperAttentionMap(nn.Module):
    """Predict source XY and relative shape on a paper-aligned mesh.

    The encoder retains spatial image features. Material-coordinate tokens read
    this memory through cross-attention, then predict a coarse sampling map.
    Refinement stages warp image features at that map's current source locations.
    Every output is a geometric field; RGB pixels are resampled downstream.
    """

    def __init__(self, config=PaperAttentionConfig()):
        super().__init__()
        self.config = config
        channels = tuple(config.base_channels * factor for factor in (1, 2, 4, 6, 8))
        packed_channels = 24 if config.coordinate_channels else 16
        self.stem = nn.Sequential(
            nn.PixelUnshuffle(2), MapBlock(packed_channels, channels[0])
        )
        self.downsample = nn.ModuleList(
            MapBlock(first, second, stride=2)
            for first, second in zip(channels[:-1], channels[1:])
        )
        memory_channels = channels[-1]
        self.paper_position = nn.Sequential(
            nn.Linear(2, memory_channels),
            nn.GELU(),
            nn.Linear(memory_channels, memory_channels),
        )
        self.image_position = (
            nn.Sequential(
                nn.Linear(2, memory_channels),
                nn.GELU(),
                nn.Linear(memory_channels, memory_channels),
            )
            if config.attention_position == "xy"
            else None
        )
        self.paper_self_attention = nn.ModuleList(
            SpatialAttentionBlock(memory_channels)
            for _ in range(config.attention_layers)
        )
        self.paper_cross_attention = nn.ModuleList(
            PaperCrossAttention(memory_channels) for _ in range(config.attention_layers)
        )
        coarse_size = config.input_size // 32
        self.coarse_head = nn.Conv2d(memory_channels, 5, 3, padding=1)
        nn.init.zeros_(self.coarse_head.weight)
        nn.init.zeros_(self.coarse_head.bias)
        self.refine = nn.ModuleList(
            AlignedPaperRefinement(
                channels[-1 - level],
                channels[-2 - level],
                coarse_size * 2 ** (level + 1),
                coarse_size * 2 ** (level + 1),
                config.maximum_displacement / 2 ** (level + 2),
            )
            for level in range(config.refinement_levels)
        )
        self.register_buffer("material", unit_coordinates(*config.grid_hw))
        self.register_buffer(
            "coarse_material",
            unit_coordinates(coarse_size, coarse_size),
            persistent=False,
        )
        self.register_buffer(
            "input_coordinates",
            2 * unit_coordinates(config.input_size, config.input_size) - 1,
            persistent=False,
        )

    def describe_mapping(self):
        return {
            "architecture": "paper-query cross-attention with source-aligned refinement",
            "refinement_iterations": self.config.refinement_levels,
            "rgb_encoder_evaluations": 1,
            "coordinate_query_model_used": True,
            "coordinate_positional_encoding_used": True,
            "material_query_encoding": "learned MLP of normalized paper XY; no Fourier bands",
            "coordinate_channels": self.config.coordinate_channels,
            "global_spatial_attention_layers": self.config.attention_layers,
            "attention_position": self.config.attention_position,
            "global_image_vector_used": False,
            "spatial_skip_connections_used": True,
            "skip_alignment": "sample spatial image features at current predicted source XY",
        }

    def encode_image(self, rgb, mask):
        if not torch.jit.is_tracing() and (
            rgb.ndim != 4
            or tuple(rgb.shape[1:])
            != (3, self.config.input_size, self.config.input_size)
            or mask.shape != (rgb.shape[0], 1, *rgb.shape[-2:])
        ):
            raise ValueError("Paper attention needs configured RGB and B1HW mask")

        mask = (mask > 0.5).to(rgb.dtype)
        inputs = [rgb * mask, mask]

        if self.config.coordinate_channels:
            inputs.append(self.input_coordinates * mask)

        features = self.stem(torch.cat(inputs, dim=1))
        skips = [features]

        for downsample in self.downsample:
            features = downsample(features)
            skips.append(features)

        return skips

    def training_predictions(self, rgb, mask):
        skips = self.encode_image(rgb, mask)
        memory = skips[-1].flatten(2).transpose(1, 2)
        coordinates = 2 * self.coarse_material.flatten(2).transpose(1, 2) - 1
        paper_position = self.paper_position(coordinates)
        image_position = None

        if self.image_position is not None:
            image_position = self.image_position(coordinates)

        tokens = paper_position.expand(rgb.shape[0], -1, -1)

        for self_attention, cross_attention in zip(
            self.paper_self_attention, self.paper_cross_attention
        ):
            tokens = self_attention(tokens, paper_position)
            tokens = cross_attention(tokens, memory, paper_position, image_position)

        paper_features = tokens.transpose(1, 2).reshape_as(skips[-1])
        coarse = torch.tanh(self.coarse_head(paper_features))
        geometry = torch.cat(
            (
                self.coarse_material + self.config.maximum_displacement * coarse[:, :2],
                coarse[:, 2:],
            ),
            dim=1,
        )
        stages = [evaluate_paper_field(geometry, self.material)]

        for refinement, image_features in zip(self.refine, reversed(skips[:-1])):
            paper_features, geometry = refinement(
                paper_features, geometry, image_features
            )
            stages.append(evaluate_paper_field(geometry, self.material))

        return stages

    def forward(self, rgb, mask):
        field = self.training_predictions(rgb, mask)[-1]
        return field[:, :2], field[:, 2:]

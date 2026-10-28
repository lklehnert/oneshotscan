"""Learn explicit source-location distributions for canonical paper points."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.dense_map import DenseMapConfig, MapBlock
from oneshotscan.geometry.paper_attention import (
    evaluate_paper_field,
    sample_image_features,
)


@dataclass(frozen=True)
class SpatialCorrespondenceConfig(DenseMapConfig):
    query_rows: int = 23
    query_cols: int = 17
    token_channels: int = 128
    query_layers: int = 3
    refinement_steps: int = 2
    likelihood_weight: float = 8.0

    def __post_init__(self):
        super().__post_init__()

        if any(
            type(value) is not int or not 3 <= value <= 257
            for value in (self.query_rows, self.query_cols)
        ):
            raise ValueError("Invalid source-correspondence query configuration")

        if (
            self.attention_layers
            or self.attention_position != "none"
            or self.coordinate_channels
        ):
            raise ValueError(
                "Source correspondence uses its own positional configuration"
            )

        if (
            type(self.token_channels) is not int
            or self.token_channels < 16
            or self.token_channels % 4
        ):
            raise ValueError("Token channels must be a positive multiple of four")

        if type(self.query_layers) is not int or not 1 <= self.query_layers <= 8:
            raise ValueError("The correspondence decoder requires one to eight layers")

        if (
            type(self.refinement_steps) is not int
            or not 1 <= self.refinement_steps <= 4
        ):
            raise ValueError(
                "The correspondence decoder requires one to four refinements"
            )

        if (
            type(self.likelihood_weight) not in {int, float}
            or not math.isfinite(self.likelihood_weight)
            or self.likelihood_weight <= 0
        ):
            raise ValueError(
                "Source-location likelihood must have a positive finite weight"
            )

    @property
    def query_hw(self):
        return self.query_rows, self.query_cols


def unit_coordinates(height, width, *, device=None, dtype=None):
    row, column = torch.meshgrid(
        torch.linspace(0, 1, height, device=device, dtype=dtype),
        torch.linspace(0, 1, width, device=device, dtype=dtype),
        indexing="ij",
    )
    return torch.stack((column, row))[None]


def positional_features(coordinates):
    """Retain coordinates and two scales of periodic spatial information."""
    channels = [coordinates]

    for frequency in (1.0, 2.0):
        phase = coordinates * (math.pi * frequency)
        channels.extend((phase.sin(), phase.cos()))

    return torch.cat(channels, dim=1)


class CorrespondenceQueryLayer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.paper_norm = nn.LayerNorm(channels)
        self.paper_attention = nn.MultiheadAttention(channels, 4, batch_first=True)
        self.image_norm = nn.LayerNorm(channels)
        self.image_attention = nn.MultiheadAttention(channels, 4, batch_first=True)
        self.feed_norm = nn.LayerNorm(channels)
        self.feed_forward = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels),
        )

    def forward(self, queries, image_tokens):
        normalized = self.paper_norm(queries)
        update, _ = self.paper_attention(
            normalized, normalized, normalized, need_weights=False
        )
        queries = queries + update
        update, _ = self.image_attention(
            self.image_norm(queries), image_tokens, image_tokens, need_weights=False
        )
        queries = queries + update
        return queries + self.feed_forward(self.feed_norm(queries))


class SpatialCorrespondenceMap(nn.Module):
    """Classify source locations, then refine the resulting geometric map.

    Every paper query considers all source feature cells. Cross-entropy supplies
    a direct localization objective alongside the existing coordinate, surface
    and topology losses. The model retains spatial image features throughout
    decoding. Its outputs contain source coordinates and a relative surface;
    the scanner constructs document pixels by sampling the original photo.
    """

    def __init__(self, config=SpatialCorrespondenceConfig()):
        super().__init__()
        self.config = config
        base = config.base_channels
        tokens = config.token_channels
        hidden = base * 2
        self.image_stem = nn.Sequential(
            nn.PixelUnshuffle(2),
            MapBlock(24, base),
            MapBlock(base, hidden, stride=2),
        )
        self.image_context = nn.Sequential(
            MapBlock(hidden, base * 4, stride=2),
            MapBlock(base * 4, base * 6, stride=2),
            MapBlock(base * 6, base * 6, dilation=2),
            MapBlock(base * 6, base * 6, dilation=4),
        )
        self.context_projection = nn.Conv2d(base * 6, tokens, 1)
        self.source_projection = nn.Conv2d(hidden, tokens, 1)
        self.source_position = nn.Conv2d(10, tokens, 1)
        self.paper_position = nn.Conv2d(10, tokens, 1)
        self.paper_queries = nn.Parameter(torch.zeros(1, tokens, *config.query_hw))
        self.query_layers = nn.ModuleList(
            CorrespondenceQueryLayer(tokens) for _ in range(config.query_layers)
        )
        self.key_norm = nn.LayerNorm(tokens)
        self.query_norm = nn.LayerNorm(tokens)
        self.query_projection = nn.Linear(tokens, tokens)
        self.key_projection = nn.Linear(tokens, tokens)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(16.0)))
        self.paper_features = nn.Sequential(
            MapBlock(tokens * 2 + 4, hidden), MapBlock(hidden, hidden)
        )
        self.initial_shape = nn.Conv2d(hidden, 3, 1)
        self.refinement = nn.Sequential(
            MapBlock(hidden * 2 + 8, hidden),
            MapBlock(hidden, hidden),
            nn.Conv2d(hidden, 5, 1),
        )
        nn.init.zeros_(self.initial_shape.weight)
        nn.init.zeros_(self.initial_shape.bias)
        nn.init.zeros_(self.refinement[-1].weight)
        nn.init.zeros_(self.refinement[-1].bias)

        self.register_buffer(
            "image_coordinates",
            unit_coordinates(config.input_size, config.input_size),
            persistent=False,
        )
        self.register_buffer(
            "paper_coordinates", unit_coordinates(*config.query_hw), persistent=False
        )
        self.register_buffer(
            "material_coordinates", unit_coordinates(*config.grid_hw), persistent=False
        )

    @property
    def material(self):
        """Expose paper coordinates through the shared inference interface."""
        return self.material_coordinates

    def describe_mapping(self):
        return {
            "architecture": "spatial source-correspondence distributions",
            "rgb_encoder_evaluations": 1,
            "global_image_vector_used": False,
            "coordinate_query_model_used": True,
            "coordinate_positional_encoding_used": True,
            "material_query_encoding": "XY with sine/cosine features at two frequencies",
            "source_location_candidates": "all encoded source cells",
            "refinement_iterations": self.config.refinement_steps,
            "spatial_skip_connections_used": True,
            "skip_alignment": "sample image features at predicted source XY",
        }

    def source_features(self, rgb, mask):
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError("Source correspondence requires batched RGB images")

        if rgb.shape[-2:] != (self.config.input_size, self.config.input_size):
            raise ValueError("RGB shape must match the model's configured input size")

        if mask.shape != (rgb.shape[0], 1, *rgb.shape[-2:]):
            raise ValueError("The predicted foreground mask must match the RGB batch")

        image_coordinates = self.image_coordinates.expand(rgb.shape[0], -1, -1, -1)
        image_input = torch.cat((rgb * mask, mask, image_coordinates), dim=1)
        fine_features = self.image_stem(image_input)
        context = self.context_projection(self.image_context(fine_features))
        context_xy = unit_coordinates(
            *context.shape[-2:], device=rgb.device, dtype=rgb.dtype
        )
        context = context + self.source_position(positional_features(context_xy))
        source_xy = unit_coordinates(
            *fine_features.shape[-2:], device=rgb.device, dtype=rgb.dtype
        )
        source = self.source_projection(fine_features)
        source = source + self.source_position(positional_features(source_xy))
        return fine_features, context, source, source_xy

    def coarse_correspondence(self, rgb, mask):
        fine_features, context, source, source_xy = self.source_features(rgb, mask)
        batch = rgb.shape[0]
        paper_xy = self.paper_coordinates.expand(batch, -1, -1, -1)
        queries = self.paper_queries + self.paper_position(
            positional_features(paper_xy)
        )
        queries = queries.flatten(2).transpose(1, 2)
        memory = context.flatten(2).transpose(1, 2)

        for layer in self.query_layers:
            queries = layer(queries, memory)

        keys = self.key_projection(self.key_norm(source.flatten(2).transpose(1, 2)))
        projected_queries = self.query_projection(self.query_norm(queries))
        normalized_queries = F.normalize(projected_queries, dim=-1, eps=1e-6)
        normalized_keys = F.normalize(keys, dim=-1, eps=1e-6)
        temperature = self.log_temperature.exp().clamp(1.0, 100.0)
        logits = torch.bmm(normalized_queries, normalized_keys.transpose(1, 2))
        logits = logits * temperature
        probabilities = logits.softmax(dim=-1)
        positions = source_xy.flatten(2).transpose(1, 2).expand(batch, -1, -1)
        expected_xy = torch.bmm(probabilities, positions)
        expected_features = torch.bmm(probabilities, keys)
        image_xy = expected_xy.transpose(1, 2).reshape(batch, 2, *self.config.query_hw)
        query_features = queries.transpose(1, 2).reshape(
            batch, self.config.token_channels, *self.config.query_hw
        )
        expected_features = expected_features.transpose(1, 2).reshape_as(query_features)
        features = self.paper_features(
            torch.cat((query_features, expected_features, image_xy, paper_xy), dim=1)
        )
        planar_shape = torch.cat(
            (paper_xy - 0.5, torch.zeros_like(paper_xy[:, :1])), dim=1
        )
        shape = planar_shape + self.initial_shape(features).tanh() * 0.5
        distribution = {
            "logits": logits,
            "query_hw": self.config.query_hw,
            "source_hw": source.shape[-2:],
        }
        return image_xy, shape, features, fine_features, distribution

    def training_predictions_with_distributions(self, rgb, mask):
        image_xy, shape, features, source, distribution = self.coarse_correspondence(
            rgb, mask
        )
        material = self.material_coordinates.expand(rgb.shape[0], -1, -1, -1)
        image_xy = evaluate_paper_field(image_xy, material)
        shape = evaluate_paper_field(shape, material)
        features = evaluate_paper_field(features, material)
        stages = [torch.cat((image_xy, shape), dim=1)]

        for _ in range(self.config.refinement_steps):
            sampled_features = sample_image_features(source, image_xy)
            sampled_rgb_mask = sample_image_features(
                torch.cat((rgb, mask), dim=1), image_xy
            )
            condition = torch.cat(
                (features, sampled_features, sampled_rgb_mask, image_xy, material),
                dim=1,
            )
            update = self.refinement(condition).tanh()
            image_xy = image_xy + update[:, :2] * 0.10
            shape = shape + update[:, 2:] * 0.10
            stages.append(torch.cat((image_xy, shape), dim=1))

        return stages, distribution

    def training_predictions(self, rgb, mask):
        stages, _ = self.training_predictions_with_distributions(rgb, mask)
        return stages

    def forward(self, rgb, mask):
        field = self.training_predictions(rgb, mask)[-1]
        return field[:, :2], field[:, 2:]


def source_location_loss(logits, target_xy, source_hw):
    """Cross-entropy for bilinear subcell targets, retaining every paper query.

    Discrete cells cover the normalized foreground crop. Out-of-crop targets
    contribute to the nearest boundary cells in this auxiliary objective. The
    scanner's coordinate losses and metrics retain their original coordinates.
    """
    if logits.ndim != 3 or target_xy.ndim != 4 or target_xy.shape[1] != 2:
        raise ValueError(
            "Expected B x queries x cells logits and B x 2 x H x W targets"
        )

    source_height, source_width = source_hw
    expected_shape = (target_xy.shape[0], target_xy.shape[2] * target_xy.shape[3])

    if logits.shape[:2] != expected_shape:
        raise ValueError("Every paper query requires a matching target")

    if min(source_hw) < 2 or logits.shape[-1] != source_height * source_width:
        raise ValueError("Source cell dimensions must match the categorical logits")

    targets = target_xy.flatten(2).transpose(1, 2)
    outside = ((targets < 0) | (targets > 1)).any(dim=-1).float().mean()
    targets = targets.clamp(0, 1)
    x = targets[..., 0] * (source_width - 1)
    y = targets[..., 1] * (source_height - 1)
    left = x.floor().long()
    top = y.floor().long()
    right = (left + 1).clamp_max(source_width - 1)
    bottom = (top + 1).clamp_max(source_height - 1)
    dx = x - left
    dy = y - top
    log_probabilities = logits.log_softmax(dim=-1)
    contributions = []

    for row, column, weight in (
        (top, left, (1 - dx) * (1 - dy)),
        (top, right, dx * (1 - dy)),
        (bottom, left, (1 - dx) * dy),
        (bottom, right, dx * dy),
    ):
        indices = (row * source_width + column).unsqueeze(-1)
        contribution = log_probabilities.gather(-1, indices).squeeze(-1)
        contributions.append(-contribution * weight)

    likelihood = torch.stack(contributions).sum(dim=0).mean()
    return likelihood, {
        "source_location_nll": likelihood,
        "source_location_outside_fraction": outside,
    }


def correspondence_supervision(distribution, target_xy, config):
    """Supervise all coarse queries without changing continuous geometry labels."""
    query_target = F.interpolate(
        target_xy,
        size=distribution["query_hw"],
        mode="bilinear",
        align_corners=True,
    )
    likelihood, components = source_location_loss(
        distribution["logits"], query_target, distribution["source_hw"]
    )
    return likelihood * config.likelihood_weight, components

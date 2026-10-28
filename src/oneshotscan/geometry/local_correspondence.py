"""Refine a coarse geometric map with supervised local correspondence distributions."""

from dataclasses import asdict, dataclass
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from oneshotscan.geometry.dense_map import DenseBackwardUNet, DenseMapConfig, MapBlock
from oneshotscan.geometry.latent_query import sample_latent_field
from oneshotscan.geometry.rectified_residual import material_lattice


@dataclass(frozen=True)
class LocalCorrespondenceConfig:
    input_size: int = 512
    grid_rows: int = 177
    grid_cols: int = 121
    base_channels: int = 24
    radius: int = 3
    search_steps_px: tuple[float, ...] = (8.0, 4.0, 2.0)
    target_sigma_steps: float = 0.75
    candidate_chunk_size: int = 1024

    def __post_init__(self):
        dimensions = (self.input_size, self.grid_rows, self.grid_cols)
        steps = tuple(self.search_steps_px)

        if (
            any(type(value) is not int for value in dimensions)
            or self.input_size % 32
            or not 128 <= self.input_size <= 1024
            or not 3 <= self.grid_rows <= 257
            or not 3 <= self.grid_cols <= 257
            or type(self.base_channels) is not int
            or self.base_channels not in {16, 24, 32, 48}
            or type(self.radius) is not int
            or not 1 <= self.radius <= 4
            or not 1 <= len(steps) <= 4
            or any(
                type(step) not in (int, float)
                or not math.isfinite(step)
                or not 0 < step <= 32
                for step in steps
            )
            or any(first < second for first, second in zip(steps, steps[1:]))
            or type(self.target_sigma_steps) not in (int, float)
            or not math.isfinite(self.target_sigma_steps)
            or not 0.25 <= self.target_sigma_steps <= 2
            or type(self.candidate_chunk_size) is not int
            or not 1 <= self.candidate_chunk_size <= 8192
        ):
            raise ValueError("Invalid local-correspondence configuration")

        object.__setattr__(self, "search_steps_px", steps)

    @property
    def grid_hw(self):
        return self.grid_rows, self.grid_cols


def sample_candidates(features, locations):
    """Keep candidate coordinates intact; bound only feature lookup locations."""
    batch, points, candidates, _ = locations.shape
    sampled = sample_latent_field(features, locations.flatten(1, 2).clamp(0, 1))
    return sampled.reshape(batch, points, candidates, features.shape[1])


def candidate_logits(features, queries, locations):
    keys = sample_candidates(features, locations)
    similarity = (queries[:, :, None] * keys).sum(-1)
    return similarity / math.sqrt(features.shape[1])


def chunked_candidate_logits(features, queries, locations, *, chunk_size):
    """Recompute candidate features during backward to bound gather memory.

    Every location and query remains in the calculation. Chunking limits the
    temporary tensors used by deterministic CUDA gather backpropagation.
    """
    chunks = []

    for start in range(0, queries.shape[1], chunk_size):
        query_chunk = queries[:, start : start + chunk_size]
        location_chunk = locations[:, start : start + chunk_size]

        if torch.is_grad_enabled() and (
            features.requires_grad or queries.requires_grad
        ):
            logits = checkpoint(
                candidate_logits,
                features,
                query_chunk,
                location_chunk,
                use_reentrant=False,
            )
        else:
            logits = candidate_logits(features, query_chunk, location_chunk)

        chunks.append(logits)

    return torch.cat(chunks, dim=1)


def correspondence_supervision(distributions, target_xy, config):
    """Supervise every query, including targets beyond a local search window.

    Out-of-window targets still contribute both coordinate and distribution
    losses. Coverage is a diagnostic; it never selects scored or trained points.
    """
    target = target_xy.flatten(2).transpose(1, 2)
    losses = []
    coverages = []
    weights = []

    for index, (logits, locations) in enumerate(distributions):
        step = config.search_steps_px[index] / (config.input_size - 1)
        delta = (locations - target[:, :, None]) / step
        labels = torch.softmax(
            -0.5 * delta.square().sum(-1) / config.target_sigma_steps**2,
            dim=-1,
        ).detach()
        losses.append(-(labels * F.log_softmax(logits, dim=-1)).sum(-1).mean())
        lower = locations.amin(dim=2)
        upper = locations.amax(dim=2)
        supported = ((target >= lower) & (target <= upper)).all(-1)
        coverages.append(supported.float().mean())
        weights.append(0.8 ** (len(distributions) - index - 1))

    if not losses:
        raise ValueError("Correspondence supervision requires predicted distributions")

    loss = sum(weight * value for weight, value in zip(weights, losses)) / sum(weights)
    return loss, {
        "correspondence_cross_entropy": loss,
        "first_window_target_coverage": coverages[0],
        "last_window_target_coverage": coverages[-1],
    }


class LocalCorrespondenceMap(nn.Module):
    """Learn source-location probabilities around a frozen coarse paper map.

    A source encoder runs once. Each refinement samples its local candidate
    features and builds a spatially contextualized paper query from the current
    map. A softmax over candidate locations yields subpixel coordinates. The
    model predicts no document pixels; final rendering samples the original RGB.
    """

    def __init__(self, coarse, config=LocalCorrespondenceConfig()):
        super().__init__()

        if type(coarse) is not DenseBackwardUNet:
            raise ValueError("Local correspondence requires a backward spatial U-Net")

        self.config = config
        self.coarse = coarse.eval().requires_grad_(False)
        channels = config.base_channels
        self.source_encoder = nn.Sequential(
            nn.PixelUnshuffle(2),
            MapBlock(16, channels, stride=2),
            MapBlock(channels, channels, dilation=2),
            MapBlock(channels, channels, dilation=4),
        )
        self.coordinate_keys = nn.Conv2d(2, channels, 1, bias=False)
        # Source features, current XY, relative XYZ and material UV.
        self.paper_context = nn.Sequential(
            MapBlock(channels + 7, 2 * channels),
            MapBlock(2 * channels, 2 * channels, dilation=2),
            MapBlock(2 * channels, 2 * channels, dilation=4),
        )
        self.query = nn.Conv2d(2 * channels, channels, 1)
        nn.init.zeros_(self.query.weight)
        nn.init.zeros_(self.query.bias)
        row, column = torch.meshgrid(
            torch.arange(-config.radius, config.radius + 1, dtype=torch.float32),
            torch.arange(-config.radius, config.radius + 1, dtype=torch.float32),
            indexing="ij",
        )
        offsets = torch.stack((column, row), dim=-1).reshape(-1, 2)
        self.register_buffer("offsets", offsets, persistent=False)
        prior = -0.5 * offsets.square().sum(-1) / 1.5**2
        self.register_buffer("prior_logits", prior, persistent=False)
        self.register_buffer("material", material_lattice(*config.grid_hw))

    def train(self, mode=True):
        super().train(mode)
        self.coarse.eval()
        return self

    def describe_mapping(self):
        return {
            "architecture": "local correspondence-distribution refinement",
            "coarse_model": self.coarse.describe_mapping(),
            "coarse_model_frozen": True,
            "rgb_encoder_evaluations": 2,
            "refinement_iterations": len(self.config.search_steps_px),
            "search_steps_input_px": list(self.config.search_steps_px),
            "candidate_locations_per_query": len(self.offsets),
            "candidate_query_chunk_size": self.config.candidate_chunk_size,
            "training_candidate_features_recomputed": True,
            "subpixel_estimation": "expected source location under local softmax",
            "global_image_vector_used": False,
            "learned_roi_sampling_used": False,
            "learned_rgb_output": False,
            "relative_shape_prediction": "unchanged frozen coarse estimate",
        }

    @torch.no_grad()
    def coarse_field(self, rgb, mask):
        expected = (3, self.config.input_size, self.config.input_size)

        if (
            rgb.ndim != 4
            or tuple(rgb.shape[1:]) != expected
            or mask.shape != (rgb.shape[0], 1, *rgb.shape[-2:])
        ):
            raise ValueError(
                "Local correspondence requires configured RGB and B1HW mask"
            )

        coarse_hw = (self.coarse.config.input_size,) * 2
        coarse_rgb = F.interpolate(
            rgb * mask, size=coarse_hw, mode="bilinear", align_corners=True
        )
        coarse_mask = F.interpolate(mask.float(), size=coarse_hw, mode="nearest")
        xy, shape = self.coarse(coarse_rgb, coarse_mask)
        return F.interpolate(
            torch.cat((xy, shape), dim=1),
            size=self.config.grid_hw,
            mode="bilinear",
            align_corners=True,
        )

    def training_predictions_with_distributions(self, rgb, mask):
        base = self.coarse_field(rgb, mask)
        source = self.source_encoder(torch.cat((rgb * mask, mask.float()), dim=1))
        source_uv = material_lattice(*source.shape[-2:]).to(source)
        source = source + self.coordinate_keys(source_uv)
        material = self.material.expand(rgb.shape[0], -1, -1, -1)
        field = base
        stages = []
        distributions = []

        for step_px in self.config.search_steps_px:
            # Each stage has its own coordinate loss. Detached centers prevent
            # later local searches from changing an earlier search's support.
            center = field[:, :2].detach()
            flattened = center.flatten(2).transpose(1, 2)
            observed = sample_latent_field(source, flattened.clamp(0, 1))
            observed = observed.transpose(1, 2).reshape(
                rgb.shape[0], self.config.base_channels, *self.config.grid_hw
            )
            context = self.paper_context(
                torch.cat((observed, center, base[:, 2:], material), dim=1)
            )
            queries = self.query(context).flatten(2).transpose(1, 2)
            offsets = self.offsets * step_px / (self.config.input_size - 1)
            locations = flattened[:, :, None] + offsets[None, None]
            logits = chunked_candidate_logits(
                source,
                queries,
                locations,
                chunk_size=self.config.candidate_chunk_size,
            )
            logits = logits + self.prior_logits
            probability = torch.softmax(logits, dim=-1)
            displacement = (probability[..., None] * offsets).sum(dim=2)
            xy = (flattened + displacement).transpose(1, 2).reshape_as(center)
            field = torch.cat((xy, base[:, 2:]), dim=1)
            stages.append(field)
            distributions.append((logits, locations))

        return stages, distributions

    def training_predictions(self, rgb, mask):
        stages, _ = self.training_predictions_with_distributions(rgb, mask)
        return stages

    def forward(self, rgb, mask):
        field = self.training_predictions(rgb, mask)[-1]
        return field[:, :2], field[:, 2:]


def save_local_correspondence_checkpoint(path, model, metadata):
    torch.save(
        {
            "format": "oneshotscan-local-correspondence-v1",
            "config": asdict(model.config),
            "coarse_config": asdict(model.coarse.config),
            "state_dict": model.state_dict(),
            "metadata": metadata,
        },
        Path(path),
    )


def load_local_correspondence_payload(payload):
    if payload.get("format") != "oneshotscan-local-correspondence-v1":
        raise ValueError("Unsupported local-correspondence checkpoint")

    coarse = DenseBackwardUNet(DenseMapConfig(**payload["coarse_config"]))
    model = LocalCorrespondenceMap(
        coarse, LocalCorrespondenceConfig(**payload["config"])
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model, payload.get("metadata", {})

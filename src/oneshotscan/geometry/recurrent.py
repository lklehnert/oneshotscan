"""Iteratively refine a paper-to-photo map using cached foreground features."""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.latent_query import PageEncoder, sample_latent_field


SCHEMA = "oneshotscan-recurrent-backward-map-v1"


@dataclass(frozen=True)
class RecurrentMapConfig:
    input_size: int = 512
    grid_rows: int = 89
    grid_cols: int = 61
    iterations: int = 4
    hidden_channels: int = 32
    feature_channels: int = 24
    image_latent: int = 256
    maximum_update: float = 0.05
    neighborhood_radius: int = 0
    spatial_initialization: bool = False
    encoder_width: int = 1

    def __post_init__(self):
        dimensions = (self.grid_rows, self.grid_cols)

        if (
            type(self.input_size) is not int
            or self.input_size not in (128, 256, 384, 512)
            or any(
                type(value) is not int or not 3 <= value <= 257 for value in dimensions
            )
            or type(self.iterations) is not int
            or not 1 <= self.iterations <= 8
            or type(self.hidden_channels) is not int
            or not 8 <= self.hidden_channels <= 96
            or type(self.feature_channels) is not int
            or not 8 <= self.feature_channels <= 64
            or type(self.image_latent) is not int
            or not 64 <= self.image_latent <= 512
            or not isinstance(self.maximum_update, (int, float))
            or isinstance(self.maximum_update, bool)
            or not 0 < self.maximum_update <= 0.2
            or type(self.neighborhood_radius) is not int
            or not 0 <= self.neighborhood_radius <= 4
            or type(self.spatial_initialization) is not bool
            or type(self.encoder_width) is not int
            or not 1 <= self.encoder_width <= 3
        ):
            raise ValueError("Invalid recurrent backward-map configuration")

    @property
    def grid_hw(self):
        return self.grid_rows, self.grid_cols


def spatial_projection(source, destination):
    return nn.Sequential(
        nn.Conv2d(source, source, 3, padding=1, groups=source),
        nn.ReLU6(),
        nn.Conv2d(source, destination, 1),
    )


class SpatialInitializer(nn.Module):
    """Retain image-aligned detail beside the global coarse-map proposal."""

    def __init__(self, feature_channels, *, context_channels=96, fine_channels=24):
        super().__init__()
        self.context = nn.Sequential(
            *[
                nn.Sequential(
                    nn.Conv2d(
                        context_channels,
                        context_channels,
                        3,
                        padding=d,
                        dilation=d,
                        groups=context_channels,
                    ),
                    nn.ReLU6(),
                    nn.Conv2d(context_channels, context_channels, 1),
                    nn.ReLU6(),
                )
                for d in (2, 4, 8)
            ]
        )
        self.context_projection = nn.Conv2d(context_channels, feature_channels, 1)
        self.fine_projection = nn.Conv2d(fine_channels, feature_channels, 1)
        self.fusion = nn.Sequential(
            spatial_projection(feature_channels, feature_channels),
            nn.ReLU6(),
            spatial_projection(feature_channels, feature_channels),
            nn.ReLU6(),
            nn.Conv2d(feature_channels, 5, 1),
        )
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, context, fine, grid_hw):
        context = context + self.context(context)
        detail = self.fine_projection(fine)
        detail = detail + F.interpolate(
            self.context_projection(context),
            size=detail.shape[-2:],
            mode="bilinear",
            align_corners=True,
        )
        detail = F.interpolate(
            detail, size=grid_hw, mode="bilinear", align_corners=True
        )
        return self.fusion(detail)


def sample_neighborhood(field, queries, radius):
    """Gather center-first local features without rerunning the RGB encoder."""
    if radius == 0:
        return sample_latent_field(field, queries)

    offsets = queries.new_tensor(
        [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)]
    )
    offsets = (
        offsets
        * radius
        / queries.new_tensor([field.shape[-1] - 1, field.shape[-2] - 1])
    )
    locations = (queries[:, :, None] + offsets).clamp(0, 1)
    samples = sample_latent_field(field, locations.flatten(1, 2))
    return samples.reshape(queries.shape[0], queries.shape[1], -1)


class MappingUpdate(nn.Module):
    """Share a spatial recurrent update across a bounded number of refinements."""

    def __init__(self, input_channels, hidden_channels):
        super().__init__()
        combined = input_channels + hidden_channels
        self.gates = spatial_projection(combined, 2 * hidden_channels)
        self.candidate = spatial_projection(combined, hidden_channels)
        self.output = spatial_projection(hidden_channels, 5)
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, hidden, observed):
        reset, update = torch.sigmoid(
            self.gates(torch.cat((hidden, observed), dim=1))
        ).chunk(2, dim=1)
        candidate = torch.tanh(
            self.candidate(torch.cat((reset * hidden, observed), dim=1))
        )
        hidden = (1 - update) * hidden + update * candidate
        return hidden, self.output(hidden)


class RecurrentBackwardNet(nn.Module):
    """Predict source coordinates and relative shape on a fixed paper lattice.

    The encoder runs once per foreground. Each update looks up its cached
    features at the current source-coordinate estimate. Final RGB pixels are
    sampled separately from the original photo by the classical rectifier.
    """

    def __init__(self, config=RecurrentMapConfig()):
        super().__init__()
        self.config = config
        widths = tuple(width * config.encoder_width for width in (16, 24, 48, 96))
        self.encoder = PageEncoder(
            4,
            widths,
            config.image_latent,
            config.input_size,
            residual=True,
        )
        self.fine_projection = nn.Conv2d(widths[1], config.feature_channels, 1)
        self.context_projection = nn.Conv2d(widths[-1], config.feature_channels, 1)
        self.coarse = nn.Linear(config.image_latent, 5 * 9 * 7)
        self.initial_hidden = nn.Linear(config.image_latent, config.hidden_channels)
        self.spatial_initializer = (
            SpatialInitializer(
                config.feature_channels,
                context_channels=widths[-1],
                fine_channels=widths[1],
            )
            if config.spatial_initialization
            else None
        )
        neighborhood_size = 9 if config.neighborhood_radius else 1
        self.update = MappingUpdate(
            neighborhood_size * config.feature_channels + 5 + 2,
            config.hidden_channels,
        )
        row, column = torch.meshgrid(
            torch.linspace(0, 1, config.grid_rows),
            torch.linspace(0, 1, config.grid_cols),
            indexing="ij",
        )
        self.register_buffer(
            "material", torch.stack((column, row))[None], persistent=False
        )
        nn.init.zeros_(self.coarse.weight)
        nn.init.zeros_(self.coarse.bias)

    def describe_mapping(self):
        return {
            "architecture": "cached foreground encoder with shared recurrent backward-map updates",
            "refinement_iterations": self.config.iterations,
            "rgb_encoder_evaluations": 1,
            "coordinate_positional_encoding_used": False,
            "global_image_vector_used": True,
            "iterative_image_feature_sampling_used": True,
        }

    def encode(self, rgb, mask):
        if not torch.jit.is_tracing() and (
            rgb.ndim != 4
            or tuple(rgb.shape[1:])
            != (3, self.config.input_size, self.config.input_size)
            or mask.shape != (rgb.shape[0], 1, *rgb.shape[-2:])
        ):
            raise ValueError("Recurrent mapping needs configured RGB and B1HW mask")

        mask = (mask > 0.5).to(rgb.dtype)
        feature = torch.cat((rgb * mask, mask), dim=1)
        skips = []

        for block in self.encoder.blocks:
            feature = block(feature)
            skips.append(feature)

        context = self.encoder.context(feature)
        vector = self.encoder.projection(self.encoder.pool(context))
        local = self.fine_projection(skips[1])
        local = local + F.interpolate(
            self.context_projection(context),
            size=local.shape[-2:],
            mode="bilinear",
            align_corners=True,
        )
        coarse = self.coarse(vector).reshape(-1, 5, 9, 7)
        coarse = F.interpolate(
            coarse, size=self.config.grid_hw, mode="bilinear", align_corners=True
        )

        if self.spatial_initializer is not None:
            coarse = coarse + self.spatial_initializer(
                context, skips[1], self.config.grid_hw
            )

        prediction = torch.cat(
            (self.material + 0.5 * torch.tanh(coarse[:, :2]), coarse[:, 2:]), dim=1
        )
        hidden = torch.tanh(self.initial_hidden(vector))[:, :, None, None]
        hidden = hidden.expand(-1, -1, *self.config.grid_hw)
        return local, prediction, hidden

    def refine(self, encoding):
        local, prediction, hidden = encoding
        material = self.material.expand(prediction.shape[0], -1, -1, -1)
        stages = []

        for _ in range(self.config.iterations):
            queries = prediction[:, :2].flatten(2).transpose(1, 2).clamp(0, 1)
            observed = sample_neighborhood(
                local, queries, self.config.neighborhood_radius
            )
            observed = observed.transpose(1, 2).reshape(
                prediction.shape[0], -1, *self.config.grid_hw
            )
            inputs = torch.cat((observed, prediction, material), dim=1)
            hidden, delta = self.update(hidden, inputs)
            displacement = self.config.maximum_update * torch.tanh(delta[:, :2])
            shape_update = 0.1 * torch.tanh(delta[:, 2:])
            prediction = prediction + torch.cat((displacement, shape_update), dim=1)
            stages.append(prediction)

        return stages

    def training_predictions(self, rgb, mask):
        return self.refine(self.encode(rgb, mask))

    def forward(self, rgb, mask):
        final = self.training_predictions(rgb, mask)[-1]
        return final[:, :2], final[:, 2:]


def initialize_recurrent(model, checkpoint):
    """Transfer a compatible model while zero-gating newly added observations."""
    source, metadata = load_recurrent_checkpoint(checkpoint)
    shared_settings = (
        "input_size",
        "grid_rows",
        "grid_cols",
        "iterations",
        "hidden_channels",
        "feature_channels",
        "image_latent",
        "maximum_update",
        "encoder_width",
    )

    if any(
        getattr(source.config, key) != getattr(model.config, key)
        for key in shared_settings
    ):
        raise ValueError("Recurrent initialization requires matching base dimensions")

    if source.config.neighborhood_radius and (
        source.config.neighborhood_radius != model.config.neighborhood_radius
    ):
        raise ValueError("Cannot remove or change a trained neighborhood")

    if source.config.spatial_initialization and not model.config.spatial_initialization:
        raise ValueError("Cannot remove a trained spatial initializer")

    destination = model.state_dict()
    transferred = []

    for name, value in source.state_dict().items():
        if name not in destination:
            raise ValueError(f"Initialization would discard trained tensor {name}")

        if value.shape == destination[name].shape:
            destination[name].copy_(value)
            transferred.append(name)
            continue

        if not name.startswith(("update.gates.", "update.candidate.")):
            raise ValueError(f"Incompatible recurrent initialization tensor {name}")

        # Recurrent inputs are hidden, center features, extra neighbors, XY/XYZ/UV.
        prefix = source.config.hidden_channels + source.config.feature_channels
        previous_channels = prefix + 7
        expanded_channels = prefix + 8 * source.config.feature_channels + 7
        columns = torch.cat(
            (
                torch.arange(prefix),
                torch.arange(expanded_channels - 7, expanded_channels),
            )
        )

        if value.shape[0] == previous_channels:
            destination[name][columns] = value
        elif value.ndim == 4 and value.shape[1] == previous_channels:
            destination[name].zero_()
            destination[name][:, columns] = value
        else:
            raise ValueError(f"Unexpected recurrent update tensor {name}")

        transferred.append(name)

    model.load_state_dict(destination, strict=True)
    return {"source_metadata": metadata, "transferred_tensors": transferred}


def save_recurrent_checkpoint(path, model, metadata):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "schema": SCHEMA,
            "config": asdict(model.config),
            "state_dict": model.state_dict(),
            "metadata": metadata,
        },
        temporary,
    )
    temporary.replace(path)


def load_recurrent_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if checkpoint.get("schema") != SCHEMA:
        raise ValueError("Expected an oneshotscan recurrent backward-map checkpoint")

    model = RecurrentBackwardNet(RecurrentMapConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint["metadata"]

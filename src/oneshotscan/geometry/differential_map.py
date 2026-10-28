"""Predict map derivatives and integrate them into a source-coordinate field."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.dense_map import DenseBackwardUNet, DenseMapConfig
from oneshotscan.geometry.latent_query import sample_latent_field


@dataclass(frozen=True)
class DifferentialMapConfig(DenseMapConfig):
    grid_rows: int = 177
    grid_cols: int = 121
    derivative_range: float = 4.0
    anchor_strength: float = 1.0

    def __post_init__(self):
        super().__post_init__()

        for value in (self.derivative_range, self.anchor_strength):
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not 0 < value <= 16
            ):
                raise ValueError("Invalid differential-map configuration")


def cosine_basis(size):
    """Orthonormal eigenvectors of the path-graph Neumann Laplacian."""
    positions = torch.arange(size, dtype=torch.float64)[:, None] + 0.5
    frequencies = torch.arange(size, dtype=torch.float64)[None]
    basis = torch.cos(math.pi * positions * frequencies / size)
    basis[:, 0] *= math.sqrt(1 / size)
    basis[:, 1:] *= math.sqrt(2 / size)
    eigenvalues = 4 * torch.sin(math.pi * frequencies.flatten() / (2 * size)).square()
    return basis, eigenvalues


class ScreenedMapIntegration(nn.Module):
    """Least-squares integration with a soft positional anchor.

    The objective is ||Dx f - gx||² + ||Dy f - gy||² + strength ||f - a||².
    Derivatives use unit paper coordinates. Separate edge observations can retain
    a sharp derivative change at a fold while the integrated positions stay
    continuous. The integration itself has no learned parameters.
    """

    def __init__(self, grid_hw, *, anchor_strength=1.0):
        super().__init__()

        if (
            len(grid_hw) != 2
            or any(type(size) is not int or size < 3 for size in grid_hw)
            or type(anchor_strength) not in (int, float)
            or not math.isfinite(anchor_strength)
            or anchor_strength <= 0
        ):
            raise ValueError("Map integration needs a valid grid and positive anchor")

        self.grid_hw = tuple(grid_hw)
        self.anchor_strength = float(anchor_strength)
        height_basis, height_values = cosine_basis(grid_hw[0])
        width_basis, width_values = cosine_basis(grid_hw[1])
        denominator = (
            self.anchor_strength
            + height_values[:, None] * (grid_hw[0] - 1) ** 2
            + width_values[None] * (grid_hw[1] - 1) ** 2
        )
        self.register_buffer("height_basis", height_basis, persistent=False)
        self.register_buffer("width_basis", width_basis, persistent=False)
        self.register_buffer("denominator", denominator, persistent=False)

    def forward(self, anchor, horizontal, vertical):
        height, width = self.grid_hw

        if not torch.jit.is_tracing() and (
            anchor.ndim != 4
            or anchor.shape[-2:] != self.grid_hw
            or horizontal.shape != (*anchor.shape[:-1], width - 1)
            or vertical.shape != (*anchor.shape[:-2], height - 1, width)
        ):
            raise ValueError("Integration needs matched vertex and edge fields")

        # Double precision keeps the low spatial modes accurate when differences
        # are multiplied by the inverse paper-grid spacing.
        output_dtype = anchor.dtype
        anchor = anchor.double()
        horizontal = horizontal.double()
        vertical = vertical.double()
        height_basis = self.height_basis.to(device=anchor.device, dtype=anchor.dtype)
        width_basis = self.width_basis.to(device=anchor.device, dtype=anchor.dtype)
        denominator = self.denominator.to(device=anchor.device, dtype=anchor.dtype)
        right_hand_side = (
            self.anchor_strength * anchor
            + (width - 1) * (F.pad(horizontal, (1, 0)) - F.pad(horizontal, (0, 1)))
            + (height - 1)
            * (F.pad(vertical, (0, 0, 1, 0)) - F.pad(vertical, (0, 0, 0, 1)))
        )
        coefficients = height_basis.T @ right_hand_side @ width_basis
        solution = height_basis @ (coefficients / denominator) @ width_basis.T
        return solution.to(output_dtype)


class DifferentialBackwardMap(DenseBackwardUNet):
    """Spatial image encoder with separately supervised map-derivative heads."""

    def __init__(self, config=DifferentialMapConfig()):
        super().__init__(config)
        self.field = nn.Conv2d(config.base_channels, 9, 3, padding=1)
        nn.init.zeros_(self.field.weight)
        nn.init.zeros_(self.field.bias)
        self.integration = ScreenedMapIntegration(
            config.grid_hw, anchor_strength=config.anchor_strength
        )
        horizontal = (self.material[..., 1:] + self.material[..., :-1]) / 2
        vertical = (self.material[..., 1:, :] + self.material[..., :-1, :]) / 2
        self.register_buffer("horizontal_locations", horizontal, persistent=False)
        self.register_buffer("vertical_locations", vertical, persistent=False)

    def describe_mapping(self):
        return {
            **super().describe_mapping(),
            "architecture": "map derivatives with screened Poisson integration",
            "mapping_representation": "positional anchor and two edge derivative fields",
            "classical_integration_used": True,
            "integration_anchor_strength": self.config.anchor_strength,
            "integration_precision": "float64 before output conversion",
            "derivative_changes_at_folds_allowed": True,
            "learned_rgb_output": False,
        }

    def fields_with_derivatives(self, rgb, mask):
        features = self.field(self.spatial_features(rgb, mask))
        batch = rgb.shape[0]

        def sample(channels, locations):
            queries = locations.flatten(2).transpose(1, 2).expand(batch, -1, -1)
            values = sample_latent_field(channels, queries)
            return values.transpose(1, 2).reshape(
                batch, channels.shape[1], *locations.shape[-2:]
            )

        anchor_values = sample(features[:, :5], self.material)
        anchor = self.material + self.config.maximum_displacement * torch.tanh(
            anchor_values[:, :2]
        )
        height, width = self.config.grid_hw
        anchor_horizontal = (anchor[..., 1:] - anchor[..., :-1]) * (width - 1)
        anchor_vertical = (anchor[..., 1:, :] - anchor[..., :-1, :]) * (height - 1)
        horizontal = anchor_horizontal + self.config.derivative_range * torch.tanh(
            sample(features[:, 5:7], self.horizontal_locations)
        )
        vertical = anchor_vertical + self.config.derivative_range * torch.tanh(
            sample(features[:, 7:9], self.vertical_locations)
        )
        xy = self.integration(anchor, horizontal, vertical)
        shape = torch.tanh(anchor_values[:, 2:])
        return torch.cat((xy, shape), dim=1), horizontal, vertical

    def predict_field(self, rgb, mask):
        field, _, _ = self.fields_with_derivatives(rgb, mask)
        return field


def derivative_supervision(horizontal, vertical, target_xy):
    """Supervise the observations before their least-squares integration."""
    height, width = target_xy.shape[-2:]
    expected_horizontal = (target_xy[..., 1:] - target_xy[..., :-1]) * (width - 1)
    expected_vertical = (target_xy[..., 1:, :] - target_xy[..., :-1, :]) * (height - 1)
    return (
        F.smooth_l1_loss(horizontal, expected_horizontal, beta=0.05)
        + F.smooth_l1_loss(vertical, expected_vertical, beta=0.05)
    ) / 2


@torch.no_grad()
def initialize_from_coordinate_model(model, previous):
    """Transfer a spatial predictor with zero derivative corrections."""
    if type(previous) is not DenseBackwardUNet:
        raise ValueError("Differential warm starts require a backward coordinate U-Net")

    fields = (
        "input_size",
        "base_channels",
        "maximum_displacement",
        "attention_layers",
        "attention_position",
        "coordinate_channels",
    )

    if any(
        getattr(model.config, name) != getattr(previous.config, name) for name in fields
    ):
        raise ValueError("Differential warm-start encoders must match")

    state = model.state_dict()
    previous_state = previous.state_dict()

    if set(state) != set(previous_state):
        raise ValueError("Differential warm-start parameter keys must match")

    # The material lattice belongs to the destination configuration. Copying
    # it from a coarser predictor would replace the new query locations.
    target_specific = {"material", "field.weight", "field.bias"}

    for name, value in previous_state.items():
        if name not in target_specific:
            state[name] = value

    model.load_state_dict(state, strict=True)
    model.field.weight.zero_()
    model.field.bias.zero_()
    model.field.weight[:5].copy_(previous.field.weight)
    model.field.bias[:5].copy_(previous.field.bias)

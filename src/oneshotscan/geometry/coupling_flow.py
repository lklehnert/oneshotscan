"""Invertible coordinate transforms for learned document geometry."""

from dataclasses import dataclass
import math

import torch
from torch import nn


@dataclass(frozen=True)
class CouplingFlowConfig:
    layers: int = 24
    knots: int = 129
    domain_minimum: float = -0.5
    domain_maximum: float = 1.5
    translation_limit: float = 0.1
    log_scale_limit: float = 0.25

    def __post_init__(self):
        if (
            type(self.layers) is not int
            or not 2 <= self.layers <= 64
            or type(self.knots) is not int
            or not 3 <= self.knots <= 513
        ):
            raise ValueError("Coordinate flows need 2–64 layers and 3–513 knots")

        scalars = (
            self.domain_minimum,
            self.domain_maximum,
            self.translation_limit,
            self.log_scale_limit,
        )
        if any(
            type(value) not in (int, float) or not math.isfinite(value)
            for value in scalars
        ):
            raise ValueError("Coordinate flow limits must be finite real numbers")

        if (
            self.domain_minimum >= self.domain_maximum
            or not 0 < self.translation_limit <= 1
            or not 0 < self.log_scale_limit <= 1
        ):
            raise ValueError("Invalid coordinate flow domain or transform limits")

    @property
    def parameter_shape(self):
        return self.layers, 2, self.knots


def interpolate_controls(controls, positions, minimum, maximum):
    """Sample one-dimensional controls, extending endpoint values outside domain."""
    knot_count = controls.shape[-1]
    position = (positions - minimum) * ((knot_count - 1) / (maximum - minimum))
    position = position.clamp(0, knot_count - 1)
    lower = position.floor().long().clamp(max=knot_count - 2)
    fraction = position - lower.to(position.dtype)
    indices = lower[:, None].expand(-1, controls.shape[1], -1)
    left = controls.gather(2, indices)
    right = controls.gather(2, indices + 1)
    return left + (right - left) * fraction[:, None]


class AffineCouplingFlow(nn.Module):
    """Compose piecewise-smooth, orientation-preserving axis transforms.

    Each layer scales and translates one coordinate using functions of the other
    coordinate. Its Jacobian determinant is positive wherever derivatives exist.
    Reversing the layers gives the inverse. This module contains no RGB predictor.

    Positive Jacobians of the continuous map do not guarantee positive corner
    Jacobians after sampling the map onto a coarse bilinear grid. The scanner's
    discrete topology and source-support checks remain necessary.
    """

    def __init__(self, config=CouplingFlowConfig()):
        super().__init__()
        self.config = config

    def _validate(self, coefficients, queries):
        if (
            coefficients.ndim != 4
            or coefficients.shape[1:] != self.config.parameter_shape
            or coefficients.shape[0] < 1
            or queries.ndim != 3
            or queries.shape[0] not in {1, coefficients.shape[0]}
            or queries.shape[1] < 1
            or queries.shape[2] != 2
            or not coefficients.is_floating_point()
            or coefficients.dtype != queries.dtype
            or coefficients.device != queries.device
        ):
            raise ValueError("Coordinate flow parameters and queries are incompatible")

    def _layer(self, coefficients, coordinates, axis, inverse):
        controls = interpolate_controls(
            coefficients,
            coordinates[..., 1 - axis],
            self.config.domain_minimum,
            self.config.domain_maximum,
        )
        log_scale = controls[:, 0].tanh() * self.config.log_scale_limit
        translation = controls[:, 1].tanh() * self.config.translation_limit
        current = coordinates[..., axis] - 0.5

        if inverse:
            updated = (current - translation) * torch.exp(-log_scale) + 0.5
            contribution = -log_scale
        else:
            updated = current * torch.exp(log_scale) + translation + 0.5
            contribution = log_scale

        if axis == 0:
            result = torch.stack((updated, coordinates[..., 1]), dim=-1)
        else:
            result = torch.stack((coordinates[..., 0], updated), dim=-1)

        return result, contribution

    def forward(self, coefficients, queries, *, inverse=False, return_logdet=False):
        self._validate(coefficients, queries)
        coordinates = queries.expand(coefficients.shape[0], -1, -1)
        log_determinant = coordinates.new_zeros(coordinates.shape[:2])
        indices = range(self.config.layers)

        if inverse:
            indices = reversed(indices)

        for index in indices:
            coordinates, contribution = self._layer(
                coefficients[:, index], coordinates, index % 2, inverse
            )
            log_determinant = log_determinant + contribution

        if return_logdet:
            return coordinates, log_determinant

        return coordinates

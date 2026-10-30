"""RGB-conditioned rational-quadratic coupling maps with analytic inverses.

Spline equations follow Durkan et al., Neural Spline Flows (2019), equations
4-8. These maps transform geometry only; source RGB supplies all output content.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def rational_quadratic_spline(values, parameters, *, inverse=False, bins=16):
    """Apply a positive-derivative spline on [-0.5, 1.5], with identity tails."""
    if parameters.shape != (*values.shape, 3 * bins - 1) or bins < 2:
        raise ValueError("Each scalar needs 3K-1 parameters for K spline bins")

    if not values.is_floating_point() or values.dtype != parameters.dtype:
        raise ValueError("Spline inputs and parameters need a shared floating dtype")

    minimum = 1e-3
    widths = minimum + (2 - bins * minimum) * F.softmax(parameters[..., :bins], dim=-1)
    heights = minimum + (2 - bins * minimum) * F.softmax(
        parameters[..., bins : 2 * bins], dim=-1
    )
    left = torch.full_like(widths[..., :1], -0.5)
    x_knots = torch.cat((left, left + widths.cumsum(dim=-1)), dim=-1)
    y_knots = torch.cat((left, left + heights.cumsum(dim=-1)), dim=-1)
    internal = minimum + F.softplus(parameters[..., 2 * bins :])
    derivatives = torch.cat(
        (torch.ones_like(left), internal, torch.ones_like(left)), dim=-1
    )
    inside = (values >= -0.5) & (values <= 1.5)
    bounded = values.clamp(-0.5, 1.5)
    knots = y_knots if inverse else x_knots
    index = (bounded[..., None] >= knots[..., 1:]).sum(dim=-1)
    index = index.clamp(max=bins - 1)

    def select(tensor, offset=0):
        return tensor.gather(-1, (index + offset)[..., None])[..., 0]

    x_left = select(x_knots)
    y_left = select(y_knots)
    width = select(widths)
    height = select(heights)
    left_derivative = select(derivatives)
    right_derivative = select(derivatives, 1)
    slope = height / width
    curvature = left_derivative + right_derivative - 2 * slope

    if inverse:
        difference = bounded - y_left
        a = height * (slope - left_derivative) + difference * curvature
        b = height * left_derivative - difference * curvature
        c = -slope * difference
        discriminant = (b.square() - 4 * a * c).clamp_min(0)
        theta = 2 * c / (-b - discriminant.sqrt())
    else:
        theta = (bounded - x_left) / width

    cross = theta * (1 - theta)
    denominator = slope + curvature * cross

    if inverse:
        transformed = x_left + theta * width
    else:
        numerator = height * (slope * theta.square() + left_derivative * cross)
        transformed = y_left + numerator / denominator

    derivative_numerator = slope.square() * (
        right_derivative * theta.square()
        + 2 * slope * cross
        + left_derivative * (1 - theta).square()
    )
    log_derivative = derivative_numerator.log() - 2 * denominator.log()

    if inverse:
        log_derivative = -log_derivative

    return (
        torch.where(inside, transformed, values),
        torch.where(inside, log_derivative, torch.zeros_like(values)),
    )


def identity_spline_parameters(reference, bins):
    shape = (*reference.shape, 3 * bins - 1)
    parameters = reference.new_zeros(shape)
    parameters[..., 2 * bins :] = math.log(math.expm1(1 - 1e-3))
    return parameters


class ConditionalSplineCoupling(nn.Module):
    def __init__(self, context_channels, *, changed_axis, bins=16, hidden=128):
        super().__init__()

        if changed_axis not in (0, 1) or not 2 <= bins <= 128:
            raise ValueError("Invalid coupling axis or bin count")

        self.changed_axis = changed_axis
        self.bins = bins
        self.network = nn.Sequential(
            nn.Linear(context_channels + 9, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3 * bins - 1),
        )
        nn.init.normal_(self.network[-1].weight, std=1e-3)
        nn.init.zeros_(self.network[-1].bias)

        with torch.no_grad():
            self.network[-1].bias[2 * bins :] = math.log(math.expm1(1 - 1e-3))

    def forward(self, points, context, *, inverse=False):
        unchanged = points[..., 1 - self.changed_axis]
        frequency = unchanged.new_tensor([1, 2, 4, 8]) * math.pi
        angle = unchanged[..., None] * frequency
        location = torch.cat((unchanged[..., None], angle.sin(), angle.cos()), dim=-1)
        features = torch.cat(
            (context[:, None].expand(-1, points.shape[1], -1), location), dim=-1
        )
        parameters = self.network(features)
        transformed, log_derivative = rational_quadratic_spline(
            points[..., self.changed_axis],
            parameters,
            inverse=inverse,
            bins=self.bins,
        )
        output = (
            torch.stack((transformed, unchanged), dim=-1)
            if self.changed_axis == 0
            else torch.stack((unchanged, transformed), dim=-1)
        )
        return output, log_derivative


class RGBSplineBijection(nn.Module):
    """Predict an injective material-to-source map and a paper aspect from RGB."""

    def __init__(self, *, layers=8, bins=16, context_channels=256, hidden=128):
        super().__init__()

        if not 2 <= layers <= 24 or context_channels < 16 or hidden < 16:
            raise ValueError("Invalid spline-model size")

        blocks = []
        previous = 3

        for channels in (32, 64, 128, 192):
            blocks.extend(
                (
                    nn.Conv2d(previous, channels, 3, stride=2, padding=1),
                    nn.GroupNorm(8, channels),
                    nn.SiLU(),
                    nn.Conv2d(channels, channels, 3, padding=1),
                    nn.GroupNorm(8, channels),
                    nn.SiLU(),
                )
            )
            previous = channels

        self.encoder = nn.Sequential(*blocks)
        self.context = nn.Sequential(
            nn.Linear(192 * 4 * 4, context_channels),
            nn.SiLU(),
            nn.Linear(context_channels, context_channels),
            nn.SiLU(),
        )
        self.frame_head = nn.Linear(context_channels, 6)
        self.aspect_head = nn.Linear(context_channels, 1)
        self.couplings = nn.ModuleList(
            ConditionalSplineCoupling(
                context_channels, changed_axis=index % 2, bins=bins, hidden=hidden
            )
            for index in range(layers)
        )
        self.configuration = {
            "layers": layers,
            "bins": bins,
            "context_channels": context_channels,
            "hidden": hidden,
        }
        nn.init.zeros_(self.frame_head.weight)
        nn.init.zeros_(self.frame_head.bias)
        nn.init.zeros_(self.aspect_head.weight)
        nn.init.zeros_(self.aspect_head.bias)

    def encode(self, rgb):
        if (
            rgb.ndim != 4
            or rgb.shape[1] != 3
            or min(rgb.shape[2:]) < 64
            or any(size % 64 for size in rgb.shape[2:])
        ):
            raise ValueError("RGB batches require spatial sizes divisible by 64")

        feature = self.encoder(rgb * 2 - 1)
        batch, channels, rows, columns = feature.shape
        # Explicit nonoverlapping means avoid adaptive-pooling CUDA ambiguity.
        pooled = feature.reshape(batch, channels, 4, rows // 4, 4, columns // 4).mean(
            dim=(3, 5)
        )
        context = self.context(pooled.flatten(1))
        raw = self.frame_head(context)
        center = 0.5 + 0.8 * raw[:, :2].tanh()
        angle = math.pi * raw[:, 2].tanh()
        scales = 0.75 * torch.exp(1.5 * raw[:, 3:5].tanh())
        shear = 1.5 * raw[:, 5].tanh()
        cosine, sine = angle.cos(), angle.sin()
        rotation = torch.stack((cosine, -sine, sine, cosine), dim=-1).reshape(-1, 2, 2)
        zero = torch.zeros_like(shear)
        triangular = torch.stack(
            (scales[:, 0], shear * scales[:, 1], zero, scales[:, 1]), dim=-1
        ).reshape(-1, 2, 2)
        frame = rotation @ triangular
        ratio = torch.exp(2.5 * self.aspect_head(context)[:, 0].tanh())
        return {"context": context, "frame": frame, "center": center, "ratio": ratio}

    def transform(self, points, encoded, *, inverse=False):
        if (
            points.ndim != 3
            or points.shape[-1] != 2
            or points.shape[0] != encoded["context"].shape[0]
        ):
            raise ValueError("Points require shape batch by count by 2")

        context = encoded["context"]
        frame = encoded["frame"]
        log_determinant = points.new_zeros(points.shape[:2])
        frame_log = torch.linalg.det(frame).log()[:, None]

        if inverse:
            centered = points - encoded["center"][:, None]
            values = torch.linalg.solve(frame, centered.transpose(1, 2)).transpose(1, 2)
            values = values + 0.5
            log_determinant = log_determinant - frame_log

            for coupling in reversed(self.couplings):
                values, local_log = coupling(values, context, inverse=True)
                log_determinant = log_determinant + local_log
        else:
            values = points

            for coupling in self.couplings:
                values, local_log = coupling(values, context)
                log_determinant = log_determinant + local_log

            values = torch.einsum("bij,bnj->bni", frame, values - 0.5)
            values = values + encoded["center"][:, None]
            log_determinant = log_determinant + frame_log

        return values, log_determinant

    def forward(self, rgb, points):
        encoded = self.encode(rgb)
        coordinates, log_determinant = self.transform(points, encoded)
        return coordinates, encoded["ratio"], log_determinant

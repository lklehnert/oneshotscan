"""Independent RGB predictors for periodic fields and pairwise material distances."""

import math

import torch
from torch import nn
from torch.nn import functional as functional

from oneshotscan.geometry.periodic_coordinates import FREQUENCIES, checked_frequencies


class DeterministicGridAverage(nn.Module):
    """Compute the four-by-four context grid with explicit slice means."""

    def forward(self, features):
        if features.ndim != 4 or min(features.shape[-2:]) < 4:
            raise ValueError("Context averaging requires at least four spatial samples")

        height, width = features.shape[-2:]
        output_rows = []

        for row in range(4):
            top = row * height // 4
            bottom = ((row + 1) * height + 3) // 4
            output_columns = []

            for column in range(4):
                left = column * width // 4
                right = ((column + 1) * width + 3) // 4
                patch = features[..., top:bottom, left:right]
                output_columns.append(patch.mean(dim=(-2, -1)))

            output_rows.append(torch.stack(output_columns, dim=-1))

        return torch.stack(output_rows, dim=-2)


class AppearanceMemory(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2),
            nn.GroupNorm(8, 24),
            nn.GELU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(48, width, 3, stride=2, padding=1),
            nn.GroupNorm(8, width),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(8, width),
            nn.GELU(),
        )
        self.context = nn.Sequential(
            DeterministicGridAverage(),
            nn.Flatten(),
            nn.Linear(width * 16, width),
            nn.GELU(),
        )

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 3 or min(image.shape[-2:]) < 32:
            raise ValueError("Appearance memory requires batched floating-point RGB")

        if not image.is_floating_point():
            raise ValueError("Appearance memory requires floating-point RGB")

        local = self.features((image - 0.5) * 2)
        return {"local": local, "global": self.context(local)}


def bilinear_feature_sample(features, queries):
    """Sample features with gather operations that support strict CUDA determinism."""
    if (
        features.ndim != 4
        or queries.ndim != 3
        or queries.shape[-1] != 2
        or queries.shape[0] != features.shape[0]
        or not features.is_floating_point()
        or not queries.is_floating_point()
    ):
        raise ValueError("Bilinear feature sampling requires matching floating batches")

    batch, channels, height, width = features.shape
    pixel = queries * queries.new_tensor([width, height]) - 0.5
    lower = pixel.floor().to(torch.long)
    fraction = pixel - lower.to(pixel.dtype)
    flattened = features.flatten(2)
    sampled = features.new_zeros((batch, channels, queries.shape[1]))

    for offset_x, offset_y in ((0, 0), (1, 0), (0, 1), (1, 1)):
        column = lower[..., 0] + offset_x
        row = lower[..., 1] + offset_y
        inside = (column >= 0) & (column < width) & (row >= 0) & (row < height)
        indices = row.clamp(0, height - 1) * width + column.clamp(0, width - 1)
        indices = indices[:, None].expand(-1, channels, -1)
        values = torch.gather(flattened, 2, indices)
        across = fraction[..., 0] if offset_x else 1 - fraction[..., 0]
        down = fraction[..., 1] if offset_y else 1 - fraction[..., 1]
        weight = across * down * inside.to(pixel.dtype)
        sampled = sampled + values * weight[:, None]

    return sampled.transpose(1, 2)


def sample_appearance(memory, queries):
    if queries.ndim != 3 or queries.shape[-1] != 2:
        raise ValueError("Queries must be batched source-frame coordinate pairs")

    if not queries.is_floating_point() or queries.shape[0] != memory["local"].shape[0]:
        raise ValueError("Source queries and image memory have incompatible batches")

    local = bilinear_feature_sample(memory["local"], queries)
    context = memory["global"][:, None].expand(-1, queries.shape[1], -1)
    frequencies = queries.new_tensor([1, 2, 4, 8, 16, 32])
    angles = 2 * math.pi * queries[..., None] * frequencies
    position = torch.cat(
        (queries, angles.sin().flatten(-2), angles.cos().flatten(-2)), dim=-1
    )
    return torch.cat((local, context, position), dim=-1)


class SineLayer(nn.Module):
    def __init__(self, incoming, outgoing, *, first=False):
        super().__init__()
        self.linear = nn.Linear(incoming, outgoing)
        self.frequency = 20.0
        bound = 1 / incoming if first else math.sqrt(6 / incoming) / self.frequency
        nn.init.uniform_(self.linear.weight, -bound, bound)
        nn.init.uniform_(self.linear.bias, -bound, bound)

    def forward(self, values):
        return torch.sin(self.frequency * self.linear(values))


class PeriodicCoordinateModel(nn.Module):
    def __init__(self, *, width=96, hidden=192, frequencies=FREQUENCIES):
        super().__init__()
        frequencies = tuple(checked_frequencies(frequencies).tolist())

        if width < 32 or width % 8 or hidden < 32:
            raise ValueError(
                "Model widths must support normalization and point features"
            )

        self.configuration = {
            "width": width,
            "hidden": hidden,
            "frequencies": list(frequencies),
        }
        self.memory = AppearanceMemory(width)
        self.point_function = nn.Sequential(
            SineLayer(2 * width + 26, hidden, first=True),
            SineLayer(hidden, hidden),
            SineLayer(hidden, hidden),
            nn.Linear(hidden, 4 * len(frequencies) + 1),
        )
        self.aspect = nn.Linear(width, 1)
        self.register_buffer("frequencies", torch.tensor(frequencies))
        nn.init.zeros_(self.aspect.weight)
        nn.init.zeros_(self.aspect.bias)

    def forward_queries(self, memory, queries):
        values = self.point_function(sample_appearance(memory, queries))
        count = len(self.frequencies)
        return {
            "codes": values[..., : 4 * count].reshape(*queries.shape[:-1], 2, count, 2),
            "foreground_logit": values[..., -1],
            "log_ratio": self.aspect(memory["global"]).squeeze(-1),
        }

    def forward(self, image, queries):
        return self.forward_queries(self.memory(image), queries)


def periodic_field_loss(
    prediction, material_uv, foreground, ratio, frequencies=FREQUENCIES
):
    codes = prediction["codes"]
    frequencies = codes.new_tensor(checked_frequencies(frequencies))
    angles = 2 * math.pi * material_uv[..., None] * frequencies
    expected = torch.stack((angles.cos(), angles.sin()), dim=-1)
    norm = torch.linalg.vector_norm(codes, dim=-1)
    unit = functional.normalize(codes, dim=-1, eps=1e-5)
    mask = foreground.to(codes.dtype)
    count = mask.sum().clamp_min(1)
    circular = ((unit - expected).square().sum(-1).mean((-1, -2)) * mask).sum() / count
    consistency = codes.new_zeros(())

    for index in range(len(frequencies) - 1):
        multiplier = int(round(float(frequencies[index + 1] / frequencies[index])))
        real = unit[..., index, 0]
        imaginary = unit[..., index, 1]
        power_real = torch.ones_like(real)
        power_imaginary = torch.zeros_like(real)

        for _ in range(multiplier):
            next_real = power_real * real - power_imaginary * imaginary
            power_imaginary = power_real * imaginary + power_imaginary * real
            power_real = next_real

        power = torch.stack((power_real, power_imaginary), dim=-1)
        discrepancy = (power - unit[..., index + 1, :]).square().sum(-1).mean(-1)
        consistency = consistency + (discrepancy * mask).sum() / count

    consistency = consistency / (len(frequencies) - 1)
    modulation = ((norm - 1).square().mean((-1, -2)) * mask).sum() / count
    positive_weight = ((mask.numel() - mask.sum()) / count).clamp(0.5, 5)
    foreground_loss = functional.binary_cross_entropy_with_logits(
        prediction["foreground_logit"], mask, pos_weight=positive_weight
    )
    aspect = functional.smooth_l1_loss(prediction["log_ratio"], ratio.log())
    loss = circular + 0.05 * consistency + 0.01 * modulation
    loss = loss + 0.1 * foreground_loss + 0.1 * aspect
    return loss, {
        "circular": circular.detach(),
        "harmonic_consistency": consistency.detach(),
        "modulation": modulation.detach(),
        "foreground": foreground_loss.detach(),
        "aspect": aspect.detach(),
    }


class PairwiseDistanceModel(nn.Module):
    def __init__(self, *, width=96, layers=2, heads=4):
        super().__init__()

        if width < 32 or width % 8 or width % heads or not 1 <= layers <= 8:
            raise ValueError("Distance-model widths, heads and layers are incompatible")

        self.configuration = {"width": width, "layers": layers, "heads": heads}
        self.memory = AppearanceMemory(width)
        self.node_input = nn.Linear(2 * width + 26, width)
        block = nn.TransformerEncoderLayer(
            width,
            heads,
            dim_feedforward=4 * width,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.relations = nn.TransformerEncoder(
            block, layers, enable_nested_tensor=False
        )
        self.pair_function = nn.Sequential(
            nn.Linear(2 * width + 4, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, 2),
        )

    def forward(self, image, queries):
        features = self.node_input(sample_appearance(self.memory(image), queries))
        features = self.relations(features)
        first, second = features[:, :, None], features[:, None, :]
        first_query, second_query = queries[:, :, None], queries[:, None, :]
        pair = torch.cat(
            (
                (first - second).abs(),
                first * second,
                (first_query - second_query).abs(),
                (first_query + second_query) / 2,
            ),
            dim=-1,
        )
        values = self.pair_function(pair)
        distances = 2 * values[..., 0].sigmoid()
        sigma = functional.softplus(values[..., 1]) + 1e-5
        diagonal = torch.eye(queries.shape[1], device=queries.device, dtype=torch.bool)
        distances = distances.masked_fill(diagonal[None], 0)
        sigma = sigma.masked_fill(diagonal[None], 0)
        return {"squared_distances": distances, "sigma": sigma}


def pairwise_distance_loss(prediction, material_uv, ratio):
    width = torch.minimum(ratio, torch.ones_like(ratio))
    height = torch.minimum(1 / ratio, torch.ones_like(ratio))
    dimensions = torch.stack((width, height), dim=-1)
    physical = material_uv * dimensions[:, None]
    expected = (physical[:, :, None] - physical[:, None, :]).square().sum(-1)
    error = prediction["squared_distances"] - expected
    count = material_uv.shape[1]
    mask = ~torch.eye(count, device=material_uv.device, dtype=torch.bool)[None]
    distance_loss = error.square().masked_select(mask).mean()
    sigma_target = error.detach().abs()
    calibration = (
        (prediction["sigma"] - sigma_target).square().masked_select(mask).mean()
    )
    return distance_loss + 0.02 * calibration, {
        "squared_distance_mse": distance_loss.detach(),
        "sigma_calibration": calibration.detach(),
    }

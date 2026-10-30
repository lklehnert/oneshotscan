"""Comparison-only geometry: an RGB triplet classifier and ordinal embedding."""

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class TripletRGBComparator(nn.Module):
    """Predict a relative-closeness logit; no coordinates or distances are output."""

    def __init__(self, width=32):
        super().__init__()

        if type(width) is not int or width < 8 or width % 8:
            raise ValueError("Comparator width must be a multiple of eight")

        layers = []
        previous = 3

        for channels in (width, width * 2, width * 4, width * 6):
            layers.extend(
                (
                    nn.Conv2d(previous, channels, 3, stride=2, padding=1),
                    nn.GroupNorm(8, channels),
                    nn.GELU(),
                    nn.Conv2d(channels, channels, 3, padding=1),
                    nn.GroupNorm(8, channels),
                    nn.GELU(),
                )
            )
            previous = channels

        self.encoder = nn.Sequential(*layers)
        self.global_context = nn.Sequential(
            nn.AdaptiveAvgPool2d((8, 8)),
            nn.Flatten(2),
        )
        self.context_position = nn.Parameter(torch.zeros(1, 64, previous))
        block = nn.TransformerEncoderLayer(
            previous,
            4,
            dim_feedforward=previous * 3,
            dropout=0,
            batch_first=True,
            norm_first=True,
        )
        self.context = nn.TransformerEncoder(block, 2, enable_nested_tensor=False)
        self.point = nn.Sequential(
            nn.Linear(previous * 2 + 6, previous),
            nn.GELU(),
            nn.Linear(previous, previous),
            nn.GELU(),
        )
        self.comparison = nn.Sequential(
            nn.Linear(previous * 3, previous * 2),
            nn.GELU(),
            nn.Linear(previous * 2, previous),
            nn.GELU(),
            nn.Linear(previous, 1),
        )

    def encode(self, photo):
        if photo.ndim != 4 or photo.shape[1] != 3 or min(photo.shape[-2:]) < 32:
            raise ValueError("Comparator input must be a batch of RGB photographs")

        features = self.encoder(photo * 2 - 1)
        tokens = self.global_context(features).transpose(1, 2)
        context = self.context(tokens + self.context_position).mean(dim=1)
        return features, context

    def compare_encoded(self, encoded, points):
        """Compare triples of source points normalized to pixel-center [-1, 1]."""
        features, context = encoded

        if (
            points.ndim != 4
            or points.shape[0] != features.shape[0]
            or points.shape[-2:] != (3, 2)
            or points.shape[1] < 1
        ):
            raise ValueError("Comparison points must have shape (batch, triples, 3, 2)")

        batch, count = points.shape[:2]
        sampled = F.grid_sample(
            features,
            points.reshape(batch, count * 3, 1, 2),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        sampled = sampled[..., 0].transpose(1, 2).reshape(batch, count, 3, -1)
        shared = context[:, None, None].expand(-1, count, 3, -1)
        position = torch.cat(
            (points, torch.sin(math.pi * points), torch.cos(math.pi * points)), dim=-1
        )
        embedded = self.point(torch.cat((sampled, shared, position), dim=-1))
        forward = torch.cat(tuple(embedded.unbind(dim=2)), dim=-1)
        reverse = torch.cat(
            (embedded[:, :, 0], embedded[:, :, 2], embedded[:, :, 1]), dim=-1
        )
        return (self.comparison(forward) - self.comparison(reverse))[..., 0]

    def forward(self, photo, points):
        return self.compare_encoded(self.encode(photo), points)


@dataclass
class OrdinalEmbedding:
    coordinates: np.ndarray
    diagnostics: dict


def ordered_comparisons(coordinates, count, *, seed=311, flip_probability=0.0):
    """Construct numeric oracle comparisons for training/screening only."""
    coordinates = np.asarray(coordinates, dtype=np.float64)

    if (
        coordinates.ndim != 2
        or coordinates.shape[1] != 2
        or len(coordinates) < 4
        or not np.isfinite(coordinates).all()
        or type(count) is not int
        or count < 1
        or not 0 <= flip_probability < 0.5
    ):
        raise ValueError("Comparison construction needs finite points and valid counts")

    generator = np.random.default_rng(seed)
    triples = generator.integers(0, len(coordinates), size=(count * 2, 3))
    distinct = (
        (triples[:, 0] != triples[:, 1])
        & (triples[:, 0] != triples[:, 2])
        & (triples[:, 1] != triples[:, 2])
    )
    triples = triples[distinct][:count]

    if len(triples) != count:
        raise ValueError("Not enough distinct triples were generated")

    first = np.square(coordinates[triples[:, 0]] - coordinates[triples[:, 1]]).sum(
        axis=1
    )
    second = np.square(coordinates[triples[:, 0]] - coordinates[triples[:, 2]]).sum(
        axis=1
    )
    swap = (first > second) ^ (generator.random(count) < flip_probability)
    triples[swap, 1:] = triples[swap, 1:][:, ::-1]
    return triples.astype(np.int64)


def realize_ordinal_geometry(
    initial_xy,
    triples,
    *,
    steps=2000,
    batch_size=16384,
    device="cpu",
    seed=317,
):
    """Recover unit-RMS coordinates using relative inequalities only.

    This is an annealed, unit-RMS logistic comparison objective. It is a distinct
    experimental variant; published SOE/t-STE recovery results are not claimed.
    Translation/rotation/reflection and global scale remain undetermined.
    """
    initial_xy = np.asarray(initial_xy, dtype=np.float64)
    triples = np.asarray(triples)

    if (
        initial_xy.ndim != 2
        or initial_xy.shape[1] != 2
        or len(initial_xy) < 4
        or not np.isfinite(initial_xy).all()
        or triples.ndim != 2
        or triples.shape[1] != 3
        or not len(triples)
        or triples.dtype.kind not in "iu"
        or (triples < 0).any()
        or (triples >= len(initial_xy)).any()
        or (np.diff(np.sort(triples, axis=1), axis=1) == 0).any()
        or type(steps) is not int
        or steps < 1
        or type(batch_size) is not int
        or batch_size < 1
    ):
        raise ValueError(
            "Ordinal realization inputs or optimization settings are invalid"
        )

    centered = initial_xy - initial_xy.mean(axis=0)
    rms = float(np.sqrt(np.mean(np.square(centered).sum(axis=-1))))

    if rms < 1e-12:
        raise ValueError("Ordinal initialization must have nonzero spread")

    torch.manual_seed(seed)
    parameter = nn.Parameter(
        torch.tensor(centered / rms, dtype=torch.float32, device=device)
    )
    comparisons = torch.as_tensor(triples, dtype=torch.long, device=device)
    optimizer = torch.optim.Adam((parameter,), lr=0.015)
    generator = torch.Generator(device=device).manual_seed(seed)
    final_loss = None

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        chosen = torch.randint(
            len(triples),
            (min(batch_size, len(triples)),),
            generator=generator,
            device=device,
        )
        selected = comparisons[chosen]
        coordinates = parameter - parameter.mean(dim=0)
        coordinates = (
            coordinates
            / coordinates.square().sum(dim=-1).mean().clamp_min(1e-12).sqrt()
        )
        near = (
            (coordinates[selected[:, 0]] - coordinates[selected[:, 1]])
            .square()
            .sum(dim=-1)
        )
        far = (
            (coordinates[selected[:, 0]] - coordinates[selected[:, 2]])
            .square()
            .sum(dim=-1)
        )
        fraction = step / max(steps - 1, 1)
        temperature = 0.1 * (0.001**fraction)
        loss = F.softplus((near - far) / temperature).mean() * temperature
        loss.backward()
        torch.nn.utils.clip_grad_norm_((parameter,), 10.0, error_if_nonfinite=True)
        optimizer.step()
        final_loss = float(loss.detach())

        with torch.no_grad():
            parameter -= parameter.mean(dim=0)
            parameter /= parameter.square().sum(dim=-1).mean().clamp_min(1e-12).sqrt()

    coordinates = parameter.detach()
    violated = 0

    with torch.no_grad():
        for start in range(0, len(triples), 65536):
            selected = comparisons[start : start + 65536]
            near = (
                (coordinates[selected[:, 0]] - coordinates[selected[:, 1]])
                .square()
                .sum(dim=-1)
            )
            far = (
                (coordinates[selected[:, 0]] - coordinates[selected[:, 2]])
                .square()
                .sum(dim=-1)
            )
            violated += int((near >= far).sum())

    result = coordinates.cpu().double().numpy()

    if not np.isfinite(result).all():
        raise ValueError("Ordinal realization produced nonfinite coordinates")

    return OrdinalEmbedding(
        result,
        {
            "points": len(initial_xy),
            "comparisons": len(triples),
            "steps": steps,
            "comparison_violation_fraction": violated / len(triples),
            "final_loss": final_loss,
            "has_boundary_constraints": False,
            "absolute_coordinate_supervision": False,
            "metric_distance_inputs": False,
        },
    )

"""Learn discrete geometry codes from training annotations, without image synthesis."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class ResidualGeometryQuantizer(nn.Module):
    """EMA residual vector quantization for geometry features only."""

    def __init__(
        self,
        dimensions=128,
        codes=1024,
        levels=4,
        *,
        decay=0.99,
        commitment=0.25,
    ):
        super().__init__()

        if (
            any(
                type(value) is not int or value < 1
                for value in (dimensions, codes, levels)
            )
            or not 0 <= decay < 1
            or not math.isfinite(commitment)
            or commitment < 0
        ):
            raise ValueError(
                "Valid geometry code dimensions and EMA settings are required"
            )

        self.dimensions = dimensions
        self.codes = codes
        self.levels = levels
        self.decay = float(decay)
        self.commitment = float(commitment)
        self.register_buffer("embeddings", torch.zeros(levels, codes, dimensions))
        self.register_buffer("ema_sums", torch.zeros(levels, codes, dimensions))
        self.register_buffer("ema_counts", torch.ones(levels, codes))
        self.register_buffer("initialized", torch.zeros(levels, dtype=torch.bool))
        self.register_buffer("updates", torch.tensor(0, dtype=torch.long))

    @torch.no_grad()
    def _sample_vectors(self, vectors, count):
        if len(vectors) >= count:
            indices = torch.randperm(len(vectors), device=vectors.device)[:count]
        else:
            indices = torch.randint(len(vectors), (count,), device=vectors.device)

        return vectors[indices]

    @torch.no_grad()
    def _initialize_level(self, level, vectors):
        selected = self._sample_vectors(vectors, self.codes)
        self.embeddings[level].copy_(selected)
        self.ema_sums[level].copy_(selected)
        self.ema_counts[level].fill_(1)
        self.initialized[level] = True

    @torch.no_grad()
    def _update_level(self, level, vectors, indices):
        counts = torch.bincount(indices, minlength=self.codes).to(vectors.dtype)
        sums = torch.zeros_like(self.ema_sums[level])
        sums.index_add_(0, indices, vectors)
        self.ema_counts[level].mul_(self.decay).add_(counts, alpha=1 - self.decay)
        self.ema_sums[level].mul_(self.decay).add_(sums, alpha=1 - self.decay)
        denominator = self.ema_counts[level].clamp_min(1e-5)
        self.embeddings[level].copy_(self.ema_sums[level] / denominator[:, None])

        if int(self.updates) % 100 == 99:
            unused = self.ema_counts[level] < 0.05
            count = int(unused.sum())

            if count:
                selected = self._sample_vectors(vectors, count)
                self.embeddings[level, unused] = selected
                self.ema_sums[level, unused] = selected
                self.ema_counts[level, unused] = 1

    def forward(self, features):
        if (
            features.ndim != 4
            or features.shape[1] != self.dimensions
            or not features.numel()
            or not torch.isfinite(features).all()
            or features.device != self.embeddings.device
        ):
            raise ValueError(
                "Finite BCHW geometry features on the codebook device are required"
            )

        if not self.training and not self.initialized.all():
            raise ValueError("Geometry codebooks must be trained before evaluation")

        batch, _, rows, columns = features.shape
        flat = features.permute(0, 2, 3, 1).reshape(-1, self.dimensions)
        flat = flat.to(self.embeddings.dtype)
        reconstruction = torch.zeros_like(flat)
        commitments = []
        assignments = []
        perplexities = []

        for level in range(self.levels):
            residual = flat - reconstruction.detach()

            if self.training and not bool(self.initialized[level]):
                self._initialize_level(level, residual.detach())

            dictionary = self.embeddings[level]
            distance = (
                residual.square().sum(dim=1, keepdim=True)
                + dictionary.square().sum(dim=1)[None]
                - 2 * residual @ dictionary.T
            )
            indices = distance.argmin(dim=1)
            chosen = F.embedding(indices, dictionary)
            commitments.append(F.mse_loss(residual, chosen.detach()))
            reconstruction = reconstruction + chosen
            assignments.append(indices.reshape(batch, rows, columns))
            counts = torch.bincount(indices, minlength=self.codes).to(flat.dtype)
            probability = counts / counts.sum()
            entropy = -(probability * probability.clamp_min(1e-10).log()).sum()
            perplexities.append(entropy.exp())

            if self.training:
                self._update_level(level, residual.detach(), indices)

        if self.training:
            self.updates.add_(1)

        quantized = flat + (reconstruction - flat).detach()
        quantized = quantized.reshape(batch, rows, columns, self.dimensions)
        quantized = quantized.permute(0, 3, 1, 2).to(features.dtype)
        return {
            "quantized": quantized,
            "indices": torch.stack(assignments, dim=1),
            "commitment_loss": torch.stack(commitments).mean() * self.commitment,
            "perplexity": torch.stack(perplexities).detach(),
        }

    def decode_indices(self, indices):
        if (
            indices.ndim != 4
            or indices.shape[1] != self.levels
            or indices.dtype != torch.long
            or not indices.numel()
            or indices.device != self.embeddings.device
            or indices.min() < 0
            or indices.max() >= self.codes
            or not self.initialized.all()
        ):
            raise ValueError(
                "Valid BLHW indices and initialized codebooks are required"
            )

        decoded = []

        for level in range(self.levels):
            decoded.append(F.embedding(indices[:, level], self.embeddings[level]))

        return torch.stack(decoded).sum(dim=0).permute(0, 3, 1, 2)


class GeometryCodeBlock(nn.Module):
    """Preserve geometry translation and scale without spatial normalization."""

    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, features):
        return features + self.layers(features) * 0.5


def _geometry_stage(input_channels, output_channels, *, downsample=False):
    return nn.Sequential(
        nn.Conv2d(
            input_channels,
            output_channels,
            3,
            stride=2 if downsample else 1,
            padding=1,
        ),
        GeometryCodeBlock(output_channels),
        GeometryCodeBlock(output_channels),
    )


class GeometryCodeAutoencoder(nn.Module):
    """Training-only representation control; its input is never a scanner input."""

    def __init__(
        self,
        grid_hw=(177, 121),
        *,
        dimensions=128,
        codes=1024,
        levels=4,
    ):
        super().__init__()

        if len(grid_hw) != 2 or any(
            type(size) is not int or size < 9 for size in grid_hw
        ):
            raise ValueError(
                "The geometry code lattice must have at least nine points per side"
            )

        self.grid_hw = tuple(grid_hw)
        self.latent_hw = tuple((size + 7) // 8 for size in grid_hw)
        self.encoder = nn.Sequential(
            _geometry_stage(3, 64),
            _geometry_stage(64, 96, downsample=True),
            _geometry_stage(96, 128, downsample=True),
            _geometry_stage(128, dimensions, downsample=True),
        )
        self.quantizer = ResidualGeometryQuantizer(dimensions, codes, levels)
        self.decoder_stem = _geometry_stage(dimensions, 128)
        self.decoder_stages = nn.ModuleList(
            (
                _geometry_stage(128, 128),
                _geometry_stage(128, 96),
                _geometry_stage(96, 64),
            )
        )
        self.geometry_head = nn.Conv2d(64, 2, 3, padding=1)
        self.aspect_head = nn.Sequential(
            nn.Linear(dimensions, 64), nn.SiLU(), nn.Linear(64, 1)
        )
        vertical, horizontal = torch.meshgrid(
            torch.linspace(-0.8, 0.8, grid_hw[0]),
            torch.linspace(-0.8, 0.8, grid_hw[1]),
            indexing="ij",
        )
        self.register_buffer(
            "reference_grid", torch.stack((horizontal, vertical))[None]
        )
        nn.init.zeros_(self.geometry_head.weight)
        nn.init.zeros_(self.geometry_head.bias)

    def encode(self, geometry, log_aspect):
        if (
            geometry.ndim != 4
            or geometry.shape[1:] != (2, *self.grid_hw)
            or log_aspect.shape != (len(geometry),)
            or not torch.isfinite(geometry).all()
            or not torch.isfinite(log_aspect).all()
        ):
            raise ValueError(
                "Complete source-coordinate labels and log aspect are required"
            )

        aspect = log_aspect[:, None, None, None].expand(-1, 1, *self.grid_hw)
        return self.encoder(torch.cat((geometry, aspect), dim=1))

    def decode(self, features):
        if features.ndim != 4 or features.shape[-2:] != self.latent_hw:
            raise ValueError("Geometry features must use the declared latent lattice")

        value = self.decoder_stem(features)
        sizes = (
            tuple((size + 3) // 4 for size in self.grid_hw),
            tuple((size + 1) // 2 for size in self.grid_hw),
            self.grid_hw,
        )

        for stage, size in zip(self.decoder_stages, sizes):
            value = F.interpolate(value, size=size, mode="bilinear", align_corners=True)
            value = stage(value)

        return {
            "geometry": self.reference_grid + self.geometry_head(value),
            "log_aspect": self.aspect_head(features.mean(dim=(-2, -1)))[:, 0],
        }

    def forward(self, geometry, log_aspect, *, quantized=True):
        features = self.encode(geometry, log_aspect)

        if quantized:
            representation = self.quantizer(features)
            decoded = self.decode(representation["quantized"])
            return {**decoded, **representation}

        decoded = self.decode(features)
        return {
            **decoded,
            "commitment_loss": features.sum() * 0,
            "perplexity": features.new_zeros(self.quantizer.levels),
        }

    def decode_indices(self, indices):
        return self.decode(self.quantizer.decode_indices(indices))


def geometry_code_loss(prediction, target_geometry, target_log_aspect):
    """Compare reconstruction and derivatives to labels; no orientation prior."""
    actual = prediction["geometry"]

    if actual.shape != target_geometry.shape or actual.shape[1] != 2:
        raise ValueError(
            "Geometry code reconstruction must match the complete target grid"
        )

    weights = torch.ones_like(target_geometry[:, :1])
    weights[..., 0, :] = 4
    weights[..., -1, :] = 4
    weights[..., :, 0] = 4
    weights[..., :, -1] = 4
    coordinate = ((actual - target_geometry).abs() * weights).sum()
    coordinate = coordinate / (2 * weights.sum())
    horizontal = (actual.diff(dim=-1) - target_geometry.diff(dim=-1)).abs().mean()
    vertical = (actual.diff(dim=-2) - target_geometry.diff(dim=-2)).abs().mean()
    derivative = horizontal + vertical
    aspect = F.l1_loss(prediction["log_aspect"], target_log_aspect)
    commitment = prediction["commitment_loss"]
    total = coordinate * 10 + derivative * 2 + aspect * 0.1 + commitment
    return {
        "loss": total,
        "coordinate_l1": coordinate,
        "derivative_l1": derivative,
        "aspect_l1": aspect,
        "commitment_loss": commitment,
    }

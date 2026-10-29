"""Learned scores for candidate source-pixel unwarpings, independent of map regression."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def patch_material_grid(centers, affine, *, side=64, span=0.18, quadratic=None):
    """Build candidate paper-space patches; no document pixels are generated."""
    if (
        centers.ndim != 3
        or centers.shape[-1] != 2
        or affine.shape != (*centers.shape[:2], 2, 2)
        or not isinstance(side, int)
        or side < 8
        or not 0 < span <= 1
        or not torch.isfinite(centers).all()
        or not torch.isfinite(affine).all()
    ):
        raise ValueError("Candidate patches need finite centers and affine maps")

    coordinate = torch.linspace(-1, 1, side, device=centers.device, dtype=centers.dtype)
    v, u = torch.meshgrid(coordinate, coordinate, indexing="ij")
    local = torch.stack((u, v), dim=-1)
    deformed = torch.einsum("bkij,hwj->bkhwi", affine, local)

    if quadratic is not None:
        if (
            quadratic.shape != (*centers.shape[:2], 2, 3)
            or not torch.isfinite(quadratic).all()
        ):
            raise ValueError(
                "Quadratic patch coefficients have shape (batch, patches, 2, 3)"
            )

        monomials = torch.stack((u.square(), u * v, v.square()), dim=-1)
        monomials = monomials - monomials.mean(dim=(0, 1), keepdim=True)
        deformed = deformed + torch.einsum("bkij,hwj->bkhwi", quadratic, monomials)

    return centers[:, :, None, None] + deformed * (span / 2)


def sampled_patches(photo, backward_xy, material_grid):
    """Differentiably sample the photograph through a candidate backward map.

    Backward-map values use the align_corners=False photo convention. Its nodes
    span the complete material square, so the first interpolation uses endpoints.
    """
    if (
        photo.ndim != 4
        or photo.shape[1] != 3
        or backward_xy.ndim != 4
        or backward_xy.shape[:2] != (len(photo), 2)
        or material_grid.ndim != 5
        or material_grid.shape[0] != len(photo)
        or material_grid.shape[-1] != 2
    ):
        raise ValueError("Patch sampling requires matched RGB, map and material grids")

    batch, patches, height, width, _ = material_grid.shape
    material = material_grid.reshape(batch, patches * height, width, 2)
    source = F.grid_sample(
        backward_xy,
        material * 2 - 1,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    source = source.reshape(batch, 2, patches, height, width).permute(0, 2, 3, 4, 1)
    pixels = (
        photo[:, None]
        .expand(-1, patches, -1, -1, -1)
        .reshape(batch * patches, 3, *photo.shape[-2:])
    )
    sampled = F.grid_sample(
        pixels,
        source.reshape(batch * patches, height, width, 2),
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    supported = ((material_grid >= 0) & (material_grid <= 1)).all(dim=-1)
    supported &= ((source >= -1) & (source <= 1)).all(dim=-1)
    return sampled.reshape(batch, patches, 3, height, width), supported


def random_patch_distortions(batch, patches, *, device, dtype, generator=None):
    """Sample area-preserving anisotropy and smooth local bending negatives."""
    angle = (
        torch.rand((batch, patches), device=device, dtype=dtype, generator=generator)
        * math.pi
    )
    strain = (
        torch.rand((batch, patches), device=device, dtype=dtype, generator=generator)
        * 2
        - 1
    ) * 0.55
    cosine, sine = angle.cos(), angle.sin()
    rotation = torch.stack((cosine, -sine, sine, cosine), dim=-1).reshape(
        batch, patches, 2, 2
    )
    diagonal = torch.diag_embed(torch.stack((strain.exp(), (-strain).exp()), dim=-1))
    affine = rotation @ diagonal @ rotation.transpose(-1, -2)
    quadratic = (
        torch.rand(
            (batch, patches, 2, 3), device=device, dtype=dtype, generator=generator
        )
        * 2
        - 1
    ) * 0.25
    magnitude = strain.abs() + quadratic.square().mean(dim=(-2, -1)).sqrt()
    return affine, quadratic, magnitude


class _EnergyBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, features):
        return features + self.layers(features)


class PatchDistortionEnergy(nn.Module):
    """Score sampled candidate patches; no coordinate or replacement-image head."""

    def __init__(self, *, width=32):
        super().__init__()

        if not isinstance(width, int) or width < 16 or width % 8:
            raise ValueError("The energy width must be a multiple of eight >=16")

        self.config = {"width": width}
        self.encoder = nn.Sequential(
            nn.Conv2d(3, width, 5, stride=2, padding=2),
            _EnergyBlock(width),
            nn.Conv2d(width, width * 2, 3, stride=2, padding=1),
            _EnergyBlock(width * 2),
            nn.Conv2d(width * 2, width * 4, 3, stride=2, padding=1),
            _EnergyBlock(width * 4),
            nn.AdaptiveAvgPool2d((3, 3)),
            nn.Flatten(),
            nn.Linear(width * 36, width * 4),
            nn.SiLU(),
            nn.Linear(width * 4, 1),
        )

    def forward(self, patches):
        if patches.ndim != 4 or patches.shape[1] != 3 or min(patches.shape[-2:]) < 16:
            raise ValueError(
                "The distortion critic requires RGB patches at least 16px wide/high"
            )

        # Suppress broad shading while retaining observed print structure.
        local_mean = F.avg_pool2d(
            F.pad(patches, (4, 4, 4, 4), mode="reflect"), 9, stride=1
        )
        detail = patches - local_mean
        scale = detail.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(0.03)
        normalized = (detail / scale).clamp(-5, 5)
        return self.encoder(normalized)[:, 0]


def ranking_loss(positive, negative, magnitude, supported=None):
    """Require geometrically perturbed views to score above their matched positive."""
    if positive.shape != negative.shape or positive.shape != magnitude.shape:
        raise ValueError(
            "Matched positive/negative scores and magnitudes must have equal shapes"
        )

    selected = (
        torch.ones_like(positive, dtype=torch.bool) if supported is None else supported
    )

    if selected.shape != positive.shape or not selected.any():
        raise ValueError("Ranking requires at least one supported, textured patch")

    margin = magnitude.clamp(0.05, 1.0)
    ranking = F.softplus(
        margin[selected] + positive[selected] - negative[selected]
    ).mean()
    anchor = positive[selected].square().mean() * 0.01
    return ranking + anchor, {
        "ranking": ranking,
        "positive_anchor": anchor,
        "pair_accuracy": (negative[selected] > positive[selected]).float().mean(),
    }

"""Cached spatial coordinate residuals with fine image-feature skips."""

import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.latent_query import ResidualImageBlock


class SpatialCoordinateRefiner(nn.Module):
    """Compute five coordinate-logit residuals once, before any point queries.

    Global task encodings orient the field. Image skips retain local fold and
    text features; positional planes distinguish locations with similar texture.
    The output is a coordinate field, never document RGB.
    """

    def __init__(self, condition_channels):
        super().__init__()
        self.condition = nn.Linear(condition_channels, 96)
        self.context = ResidualImageBlock(98, 64)
        self.up_eighth = ResidualImageBlock(64 + 48, 64)
        self.up_quarter = ResidualImageBlock(64 + 24, 32)
        self.up_half = ResidualImageBlock(32 + 16, 24)
        self.head = nn.Conv2d(24, 5, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, coarse, skips, condition):
        height, width = coarse.shape[-2:]
        row, column = torch.meshgrid(
            torch.linspace(-1, 1, height, device=coarse.device, dtype=coarse.dtype),
            torch.linspace(-1, 1, width, device=coarse.device, dtype=coarse.dtype),
            indexing="ij",
        )
        position = torch.stack((column, row), 0)[None]
        position = position.expand(coarse.shape[0], -1, -1, -1)
        global_field = self.condition(condition)[:, :, None, None]
        feature = self.context(torch.cat((coarse + global_field, position), 1))
        stages = (self.up_eighth, self.up_quarter, self.up_half)

        for stage, skip in zip(stages, reversed(skips), strict=True):
            feature = F.interpolate(
                feature, size=skip.shape[-2:], mode="bilinear", align_corners=True
            )
            feature = stage(torch.cat((feature, skip), 1))

        return self.head(feature)

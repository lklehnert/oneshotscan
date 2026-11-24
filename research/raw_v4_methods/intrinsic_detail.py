"""Add fine source-photo light structure to a frozen coarse field."""

import torch
from torch import nn
from torch.nn import functional as F

from research.raw_v4_methods.intrinsic_model import MAX_LOG_GAIN


class DetailHead(nn.Module):
    """A bounded residual, mainly achromatic, with no RGB synthesis head."""

    def __init__(self, width=24):
        super().__init__()
        self.features = nn.Conv2d(13, width, 3, padding=1)
        self.context = nn.ModuleList(
            nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation)
            for dilation in (1, 2, 4, 8, 1)
        )
        self.gain = nn.Conv2d(width, 4, 1)
        nn.init.zeros_(self.gain.weight)
        nn.init.zeros_(self.gain.bias)

    def forward(self, photo, paper, prior):
        envelope = F.max_pool2d(photo, 7, stride=1, padding=3)
        coarse_envelope = F.max_pool2d(photo, 19, stride=1, padding=9)
        features = torch.cat(
            (
                2 * photo - 1,
                2 * envelope - 1,
                2 * (coarse_envelope - envelope),
                paper,
                prior / MAX_LOG_GAIN,
            ),
            dim=1,
        )
        state = F.silu(self.features(features))
        for conv in self.context:
            state = state + 0.5 * F.silu(conv(state))

        residual = self.gain(state).float().tanh()
        delta = 0.52 * residual[:, :1] + 0.10 * residual[:, 1:]
        return (prior + delta).clamp(0, MAX_LOG_GAIN)


class RefinedIntrinsic(nn.Module):
    def __init__(self, base, base_edge, detail):
        super().__init__()
        self.base = base
        self.base_edge = base_edge
        self.detail = detail

    def prior(self, photo, paper):
        base_shape = (self.base_edge, self.base_edge)
        small = F.interpolate(photo, size=base_shape, mode="area")
        small_paper = F.interpolate(paper, size=base_shape, mode="area")
        coarse = self.base(small, small_paper).float()
        return F.interpolate(
            coarse, size=photo.shape[-2:], mode="bilinear", align_corners=False
        )

    def forward(self, photo, paper):
        return self.detail(photo, paper, self.prior(photo, paper))

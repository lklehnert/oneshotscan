"""A multiscale source-photo predictor of log-light attenuation only."""

import math

import torch
from torch import nn
from torch.nn import functional as F


MAX_LOG_GAIN = math.log(6)


class ConvPair(nn.Sequential):
    def __init__(self, channels_in, channels_out):
        super().__init__(
            nn.Conv2d(channels_in, channels_out, 3, padding=1),
            nn.GroupNorm(4, channels_out),
            nn.SiLU(),
            nn.Conv2d(channels_out, channels_out, 3, padding=1),
            nn.GroupNorm(4, channels_out),
            nn.SiLU(),
        )


class IntrinsicNet(nn.Module):
    """Dense gain with full-page context, multiscale edges and no RGB head."""

    def __init__(self, width=24):
        super().__init__()
        widths = (width, width * 2, width * 3, width * 4, width * 5)
        self.encoder = nn.ModuleList(
            ConvPair(a, b) for a, b in zip((7, *widths[:-1]), widths, strict=True)
        )
        self.global_context = nn.Sequential(
            nn.Conv2d(widths[-1], widths[-1], 1), nn.SiLU()
        )
        self.decoder = nn.ModuleList(
            ConvPair(a + b, b)
            for a, b in zip(widths[:0:-1], widths[-2::-1], strict=True)
        )
        self.gain = nn.Conv2d(width, 3, 1)
        nn.init.normal_(self.gain.weight, std=0.01)
        nn.init.constant_(self.gain.bias, -3.3)

    def forward(self, photo, paper):
        # A small brightness envelope makes it easier to distinguish narrow
        # ink strokes from the luminance of surrounding paper.
        envelope = F.max_pool2d(photo, kernel_size=7, stride=1, padding=3)
        x = torch.cat((2 * photo - 1, 2 * envelope - 1, paper), dim=1)
        skips = []
        for stage in self.encoder[:-1]:
            x = stage(x)
            skips.append(x)
            x = F.avg_pool2d(x, 2)

        x = self.encoder[-1](x)
        x = x + self.global_context(x.mean(dim=(-2, -1), keepdim=True))
        for stage, skip in zip(self.decoder, reversed(skips), strict=True):
            x = F.interpolate(
                x, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            x = stage(torch.cat((x, skip), dim=1))

        return MAX_LOG_GAIN * self.gain(x).sigmoid()


def with_context(photo, paper, *, enabled=True):
    """Ablate outside RGB without changing image coordinates or the mask."""
    if enabled:
        return photo

    return torch.where(paper >= 0.5, photo, 0.5)


def masked_mean(values, paper):
    if values.shape != paper.shape:
        paper = paper.expand_as(values)

    return (values * paper).sum() / paper.sum().clamp_min(1)


def srgb_linear(value):
    return torch.where(
        value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055).pow(2.4)
    )


def training_objective(
    prediction, truth, photo, target, paper, *, detail_weight=0, clean_weight=0.17
):
    attenuation = masked_mean((prediction - truth).abs(), paper)
    # Penalize leaked illumination edges across true print and discourage
    # blur at known cast-shadow borders. Use both fine and broad differences.
    residual = prediction - truth
    derivative = 0.0
    for stride in (1, 4):
        dy = (residual[..., stride:, :] - residual[..., :-stride, :]).abs()
        dx = (residual[..., :, stride:] - residual[..., :, :-stride]).abs()
        derivative += masked_mean(dy, paper[..., stride:, :] * paper[..., :-stride, :])
        derivative += masked_mean(dx, paper[..., :, stride:] * paper[..., :, :-stride])

    light_removed = srgb_linear(photo) * torch.exp(prediction)
    reflected = masked_mean((light_removed - srgb_linear(target)).abs(), paper)
    clean = paper * (truth.max(dim=1, keepdim=True).values < 0.018)
    false_gain = masked_mean(prediction, clean)
    loss = (
        attenuation + 0.17 * derivative + 0.55 * reflected + clean_weight * false_gain
    )

    if detail_weight:
        # Narrow creases occupy little area. Give known local deficits their
        # own supervision, without deriving the supervision mask from print.
        box = max(5, 2 * (min(truth.shape[-2:]) // 24) + 1)

        def local_mean(values):
            return F.avg_pool2d(values, box, stride=1, padding=box // 2)

        mean_gain = local_mean(truth * paper) / local_mean(paper).clamp_min(0.03)
        deficit = (truth - mean_gain).mean(dim=1, keepdim=True)
        detail = ((deficit - 0.06) / 0.30).clamp(0, 1) * paper
        loss += detail_weight * masked_mean(residual.abs(), detail)

    return loss

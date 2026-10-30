"""RGB prediction of source-plane intrinsic metric and page foreground.

The model predicts two trace-free log-metric coefficients. Coordinates and page
aspect are computed later by a classical metric solve. All weights start from
random initialization; no coarse mapper or externally trained model is used.
"""

import torch
from torch import nn
from torch.nn import functional as F


class _MetricBlock(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        groups = min(8, output_channels)
        self.body = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, output_channels),
            nn.GELU(),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, output_channels),
            nn.GELU(),
        )

    def forward(self, features):
        return self.body(features)


class MetricEstimator(nn.Module):
    def __init__(self, base_channels=24):
        super().__init__()

        if type(base_channels) is not int or base_channels < 8 or base_channels % 8:
            raise ValueError("Metric model width must be a positive multiple of eight")

        self.base_channels = base_channels
        channels = [base_channels * scale for scale in (1, 2, 4, 8, 12)]
        self.encoder = nn.ModuleList()
        previous = 3

        for current in channels:
            self.encoder.append(_MetricBlock(previous, current))
            previous = current

        self.context = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels[-1], channels[-1], 1),
            nn.GELU(),
            nn.Conv2d(channels[-1], channels[-1], 1),
        )
        self.decoder = nn.ModuleList(
            [
                _MetricBlock(channels[index + 1] + channels[index], channels[index])
                for index in reversed(range(len(channels) - 1))
            ]
        )
        self.metric_head = nn.Conv2d(channels[0], 2, 1)
        self.foreground_head = nn.Conv2d(channels[0], 1, 1)
        nn.init.normal_(self.metric_head.weight, std=0.002)
        nn.init.zeros_(self.metric_head.bias)

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("Metric estimation requires a batch of three-channel RGB")

        features = image * 2 - 1
        skipped = []

        for index, block in enumerate(self.encoder):
            if index:
                features = F.avg_pool2d(features, 2, ceil_mode=True)

            features = block(features)
            skipped.append(features)

        features = features + self.context(features)

        for block, skip in zip(self.decoder, reversed(skipped[:-1])):
            features = F.interpolate(
                features, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            features = block(torch.cat((features, skip), dim=1))

        coefficients = self.metric_head(features).float()
        return {
            "log_metric": 8 * torch.tanh(coefficients / 8),
            "foreground_logits": self.foreground_head(features).float(),
        }


def metric_estimation_loss(prediction, target):
    coefficients = prediction["log_metric"]
    expected = target["log_metric"]
    supported = target["metric_supported"]
    foreground = target["foreground"]
    logits = prediction["foreground_logits"]

    if (
        coefficients.shape != expected.shape
        or supported.shape != expected[:, :1].shape
        or foreground.shape != logits.shape
        or foreground.shape != supported.shape
    ):
        raise ValueError(
            "Metric predictions and supervised fields must share image frames"
        )

    if not bool((supported.flatten(1).sum(dim=1) > 0).all()):
        raise ValueError("Every training capture needs supported metric targets")

    weights = supported * (
        1 + 0.5 * torch.linalg.vector_norm(expected, dim=1, keepdim=True)
    )
    metric_error = F.smooth_l1_loss(coefficients, expected, beta=0.05, reduction="none")
    metric = (
        (metric_error * weights).flatten(1).sum(dim=1)
        / (2 * weights.flatten(1).sum(dim=1))
    ).mean()
    gradient_losses = []

    for axis in (2, 3):
        difference = torch.diff(coefficients - expected, dim=axis)
        first = [slice(None)] * 4
        second = [slice(None)] * 4
        first[axis] = slice(1, None)
        second[axis] = slice(None, -1)
        neighbor_support = supported[tuple(first)] * supported[tuple(second)]
        denominator = (2 * neighbor_support.sum()).clamp_min(1)
        gradient_losses.append(
            (difference.abs() * neighbor_support).sum() / denominator
        )

    gradient = torch.stack(gradient_losses).mean()
    cross_entropy = F.binary_cross_entropy_with_logits(logits, foreground)
    probability = torch.sigmoid(logits)
    intersection = (probability * foreground).flatten(1).sum(dim=1)
    denominator = (probability + foreground).flatten(1).sum(dim=1)
    dice = (1 - (2 * intersection + 1) / (denominator + 1)).mean()
    loss = metric + 0.2 * gradient + 0.5 * cross_entropy + 0.5 * dice
    return loss, {
        "metric": metric.detach(),
        "metric_gradient": gradient.detach(),
        "foreground_bce": cross_entropy.detach(),
        "foreground_dice": dice.detach(),
    }

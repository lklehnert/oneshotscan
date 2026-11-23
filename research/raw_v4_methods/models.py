"""Small coordinate and gain estimators; neither model outputs RGB content."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from research.raw_v4_methods.synthetic import GRID_HW, MAX_DELTA, MAX_GAIN


def _block(in_channels, out_channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
        nn.GroupNorm(4, out_channels),
        nn.SiLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.GroupNorm(4, out_channels),
        nn.SiLU(),
    )


class Pyramid(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.first = _block(in_channels, 16, stride=2)
        self.second = _block(16, 24, stride=2)
        self.third = _block(24, 40, stride=2)
        self.join = _block(64, 24)
        self.head = nn.Conv2d(24, out_channels, 1)

    def forward(self, inputs):
        first = self.first(inputs)
        second = self.second(first)
        deep = self.third(second)
        up = F.interpolate(
            deep, size=second.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.head(self.join(torch.cat([second, up], dim=1)))


class CoordinateField(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = Pyramid(6, 2)
        yy, xx = torch.meshgrid(
            torch.linspace(0, math.pi, GRID_HW[0]),
            torch.linspace(0, math.pi, GRID_HW[1]),
            indexing="ij",
        )
        taper = torch.sin(yy) * torch.sin(xx)
        taper[[0, -1], :] = 0
        taper[:, [0, -1]] = 0
        self.register_buffer("taper", taper)

    def forward(self, rgb):
        gray = rgb.mean(dim=1, keepdim=True)
        mean = F.avg_pool2d(gray, 11, stride=1, padding=5, count_include_pad=False)
        h, w = rgb.shape[-2:]
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, h, device=rgb.device, dtype=rgb.dtype),
            torch.linspace(-1, 1, w, device=rgb.device, dtype=rgb.dtype),
            indexing="ij",
        )
        coords = torch.stack([xx, yy]).expand(rgb.shape[0], -1, -1, -1)
        values = self.network(torch.cat([rgb, gray - mean, coords], dim=1))
        values = F.interpolate(
            values, size=GRID_HW, mode="bilinear", align_corners=True
        )
        return values.tanh() * (MAX_DELTA * self.taper)


class GainField(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = Pyramid(7, 3)
        nn.init.constant_(self.network.head.bias, -2.2)

    def forward(self, rgb, valid):
        masked = rgb * valid
        envelope = F.max_pool2d(masked, 7, stride=1, padding=3)
        output = self.network(torch.cat([masked, envelope, valid], dim=1))
        output = F.interpolate(
            output, size=rgb.shape[-2:], mode="bilinear", align_corners=False
        )
        return output.sigmoid() * math.log(MAX_GAIN)

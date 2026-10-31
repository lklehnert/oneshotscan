"""Positive-only density of sampled document pixels using affine couplings."""

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn


@dataclass(frozen=True)
class DensityConfig:
    side: int = 24
    width: int = 48
    layers: int = 8
    logit_margin: float = 0.05
    scale_bound: float = 0.8

    def __post_init__(self):
        if self.side < 8 or self.side % 2 or self.width < 8 or self.layers < 2:
            raise ValueError("Density dimensions require even side >=8 and layers >=2")

        if not 0 < self.logit_margin < 0.5 or not 0 < self.scale_bound <= 2:
            raise ValueError("Density logit margin and scale bound are invalid")


class AffineCoupling(nn.Module):
    def __init__(self, side, width, parity, scale_bound):
        super().__init__()
        y, x = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
        self.register_buffer("mask", ((x + y + parity) % 2).float()[None, None])
        self.scale_bound = scale_bound
        self.conditioner = nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(width, 2, 3, padding=1),
        )
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)

    def parameters_at(self, fixed):
        raw_scale, translation = self.conditioner(fixed).chunk(2, dim=1)
        log_scale = self.scale_bound * raw_scale.tanh() * (1 - self.mask)
        translation = translation * (1 - self.mask)
        return log_scale, translation

    def forward(self, values):
        fixed = values * self.mask
        log_scale, translation = self.parameters_at(fixed)
        transformed = fixed + (1 - self.mask) * values * log_scale.exp() + translation
        return transformed, log_scale.flatten(1).sum(dim=1)

    def inverse(self, transformed):
        fixed = transformed * self.mask
        log_scale, translation = self.parameters_at(fixed)
        return (
            fixed + (1 - self.mask) * (transformed - translation) * (-log_scale).exp()
        )


class FlatPatchDensity(nn.Module):
    """Evaluate a grayscale patch density without a geometry or image-output head.

    The change-of-variables Jacobian includes the bounded logit preprocessing.
    Scores describe this continuous patch model; they do not establish a useful
    geometric objective or a calibrated probability for a physical document.
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = config or DensityConfig()
        self.couplings = nn.ModuleList(
            AffineCoupling(
                self.config.side,
                self.config.width,
                index % 2,
                self.config.scale_bound,
            )
            for index in range(self.config.layers)
        )

    def encode(self, patches):
        if patches.ndim != 4 or patches.shape[1:] != (
            1,
            self.config.side,
            self.config.side,
        ):
            raise ValueError("Density patches require shape (batch, 1, side, side)")

        if (
            not torch.isfinite(patches).all()
            or (patches < 0).any()
            or (patches > 1).any()
        ):
            raise ValueError("Density pixels must be finite and within [0, 1]")

        margin = self.config.logit_margin
        bounded = margin + (1 - 2 * margin) * patches
        values = bounded.log() - torch.log1p(-bounded)
        log_jacobian = (
            (math.log(1 - 2 * margin) - bounded.log() - torch.log1p(-bounded))
            .flatten(1)
            .sum(dim=1)
        )

        for coupling in self.couplings:
            values, contribution = coupling(values)
            log_jacobian = log_jacobian + contribution

        return values, log_jacobian

    def forward(self, patches):
        values, log_jacobian = self.encode(patches)
        base = -0.5 * (values.square() + math.log(2 * math.pi))
        return base.flatten(1).sum(dim=1) + log_jacobian

    def save(self, path, *, receipt):
        torch.save(
            {
                "schema": "oneshotscan-flat-patch-density-v1",
                "config": asdict(self.config),
                "state_dict": self.state_dict(),
                "receipt": receipt,
            },
            path,
        )

    @classmethod
    def load(cls, path, *, device="cpu"):
        payload = torch.load(path, map_location="cpu", weights_only=True)

        if payload.get("schema") != "oneshotscan-flat-patch-density-v1":
            raise ValueError("Unsupported document density checkpoint")

        model = cls(DensityConfig(**payload["config"]))
        model.load_state_dict(payload["state_dict"], strict=True)
        model.to(device).eval()
        return model, payload["receipt"]

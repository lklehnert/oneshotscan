"""Bounded-cost model 5: continuous illumination fields from geometry and SH."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.lighting.illumination_model import to_srgb
from oneshotscan.lighting.spherical_lighting import render_irradiance


SCHEMA = "oneshotscan-mobile-conditioned-field-v1"


@dataclass(frozen=True)
class MobileCorrectionConfig:
    width: int = 16
    detail_width: int = 8
    correction_space: str = "encoded"
    max_gain: float = 8.0
    paper_white: float = 0.97
    minimum_field: float = 0.001

    def __post_init__(self):
        if (
            not isinstance(self.width, int)
            or isinstance(self.width, bool)
            or not 8 <= self.width <= 32
            or self.width % 8
            or not isinstance(self.detail_width, int)
            or isinstance(self.detail_width, bool)
            or not 4 <= self.detail_width <= 16
            or self.correction_space != "encoded"
            or not np.isfinite(self.max_gain)
            or not 1 <= self.max_gain <= 16
            or not 0.5 <= self.paper_white <= 0.99
            or not 0 < self.minimum_field < 0.05
        ):
            raise ValueError("Invalid mobile correction widths or field bounds")


class FieldBlock(nn.Module):
    def __init__(self, source, destination, *, stride=1, dilation=1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(
                source,
                source,
                3,
                stride=stride,
                padding=dilation,
                dilation=dilation,
                groups=source,
            ),
            nn.ReLU6(),
            nn.Conv2d(source, destination, 1),
            nn.ReLU6(),
        )
        self.residual = stride == 1 and source == destination

    def forward(self, feature):
        output = self.layers(feature)
        return F.relu6(feature + output) if self.residual else output


class MobileCorrectionNet(nn.Module):
    """Estimate lighting, then apply gains to the original scan outside the net.

    Expensive context processing stays on a bounded working image. Only narrow
    depthwise blocks run at the output resolution. The continuous field avoids
    threshold decisions in the older paper-classifier correction graph.
    """

    def __init__(self, config=MobileCorrectionConfig()):
        super().__init__()
        self.config = config
        width = config.width
        self.stem = nn.Sequential(
            nn.Conv2d(18, width, 3, stride=2, padding=1), nn.ReLU6()
        )
        self.encoder = nn.ModuleList(
            [
                FieldBlock(width, 2 * width, stride=2),
                FieldBlock(2 * width, 3 * width, stride=2),
                FieldBlock(3 * width, 4 * width, stride=2),
            ]
        )
        self.context = nn.Sequential(
            *[FieldBlock(4 * width, 4 * width, dilation=d) for d in (1, 2, 4, 8)]
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(6 * width, 2 * width, 1),
            nn.ReLU6(),
            FieldBlock(2 * width, 2 * width),
            FieldBlock(2 * width, 2 * width),
        )
        self.coarse_head = nn.Conv2d(2 * width, 3, 1)
        detail = config.detail_width
        self.detail = nn.Sequential(
            nn.Conv2d(24, detail, 1),
            nn.ReLU6(),
            FieldBlock(detail, detail),
            FieldBlock(detail, detail),
        )
        self.detail_head = nn.Conv2d(detail, 3, 1)

        for head in (self.coarse_head, self.detail_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, image, prior, support, geometry, coefficients):
        if not torch.jit.is_tracing():
            if (
                image.ndim != 4
                or image.shape[1] != 3
                or prior.shape != image.shape
                or support.shape != (image.shape[0], 1, *image.shape[2:])
                or geometry.shape != (image.shape[0], 8, *image.shape[2:])
                or coefficients.shape != (image.shape[0], 3, 9)
                or min(image.shape[2:]) < 16
            ):
                raise ValueError(
                    "Mobile correction needs RGB/prior, support, geometry and RGB SH"
                )

        diffuse = to_srgb(
            render_irradiance(coefficients, geometry[:, :3]).clamp(0.005, 1)
        )
        encoded_prior = to_srgb(prior).clamp(self.config.minimum_field, 1)
        conditioning = torch.cat(
            (image, encoded_prior, support, geometry, diffuse), dim=1
        )
        work_hw = (224, 320) if image.shape[-1] > image.shape[-2] else (320, 224)
        coarse = F.interpolate(
            conditioning, work_hw, mode="bilinear", align_corners=False
        )
        feature = self.stem(coarse)
        fine = self.encoder[0](feature)
        feature = self.context(self.encoder[2](self.encoder[1](fine)))
        feature = F.interpolate(
            feature, fine.shape[2:], mode="bilinear", align_corners=False
        )
        feature = self.fusion(torch.cat((feature, fine), dim=1))
        log_delta = np.log(4.0) * torch.tanh(self.coarse_head(feature))
        log_delta = F.interpolate(
            log_delta, image.shape[2:], mode="bilinear", align_corners=False
        )
        global_field = (encoded_prior * torch.exp(log_delta)).clamp(
            self.config.minimum_field, 1
        )
        high_pass = image - F.avg_pool2d(image, 5, stride=1, padding=2)
        local = torch.cat(
            (
                image,
                global_field,
                encoded_prior,
                geometry,
                diffuse,
                support,
                high_pass,
            ),
            dim=1,
        )
        local = self.detail(local)
        residual = np.log(4.0) * torch.tanh(self.detail_head(local))
        return (global_field * torch.exp(residual)).clamp(self.config.minimum_field, 1)


def save_mobile_checkpoint(path, model, metadata):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "schema": SCHEMA,
            "config": asdict(model.config),
            "state_dict": model.state_dict(),
            "metadata": metadata,
        },
        temporary,
    )
    temporary.replace(path)


def load_mobile_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if checkpoint.get("schema") != SCHEMA:
        raise ValueError("Expected a mobile geometry/SH correction checkpoint")

    model = MobileCorrectionNet(MobileCorrectionConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint["metadata"]

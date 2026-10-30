"""Fresh RGB prediction of camera-frame surface normals and camera parameters."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class NormalFeatureBlock(nn.Module):
    def __init__(self, input_channels, output_channels, *, stride=1):
        super().__init__()
        self.projection = nn.Conv2d(
            input_channels, output_channels, 3, stride=stride, padding=1
        )
        self.normalization = nn.GroupNorm(8, output_channels)
        self.spatial = nn.Sequential(
            nn.Conv2d(
                output_channels,
                output_channels,
                5,
                padding=2,
                groups=output_channels,
            ),
            nn.GroupNorm(8, output_channels),
            nn.GELU(),
            nn.Conv2d(output_channels, 2 * output_channels, 1),
            nn.GELU(),
            nn.Conv2d(2 * output_channels, output_channels, 1),
        )

    def forward(self, features):
        features = F.gelu(self.normalization(self.projection(features)))
        return features + self.spatial(features)


class NormalCameraNet(nn.Module):
    """Predict orientation and camera calibration, with no page-map output.

    All weights are randomly initialized. Camera parameters describe the resized
    RGB frame. Absolute depth and material coordinates are absent from the heads.
    """

    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList(
            [
                NormalFeatureBlock(3, 32, stride=2),
                NormalFeatureBlock(32, 64, stride=2),
                NormalFeatureBlock(64, 128, stride=2),
                NormalFeatureBlock(128, 256, stride=2),
            ]
        )
        self.decoder = nn.ModuleList(
            [
                NormalFeatureBlock(256 + 128, 128),
                NormalFeatureBlock(128 + 64, 64),
                NormalFeatureBlock(64 + 32, 48),
            ]
        )
        self.normal_head = nn.Conv2d(48, 3, 1)
        self.foreground_head = nn.Conv2d(48, 1, 1)
        self.camera_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(256 * 16, 384),
            nn.GELU(),
            nn.Linear(384, 5),
        )
        nn.init.zeros_(self.normal_head.bias)

        with torch.no_grad():
            self.normal_head.bias[2] = -1

        nn.init.zeros_(self.camera_head[-1].weight)

        with torch.no_grad():
            self.camera_head[-1].bias.copy_(torch.tensor([0, 0, 0.5, 0.5, 0]))

    def forward(self, photo):
        if (
            photo.ndim != 4
            or photo.shape[1] != 3
            or min(photo.shape[-2:]) < 32
            or not torch.is_floating_point(photo)
        ):
            raise ValueError("Normal prediction requires floating B by 3 by H by W RGB")

        features = []
        current = photo

        for block in self.encoder:
            current = block(current)
            features.append(current)

        camera = self.camera_head(features[-1])

        for block, skip in zip(self.decoder, reversed(features[:-1])):
            current = F.interpolate(
                current, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            current = block(torch.cat((current, skip), dim=1))

        normals = F.normalize(self.normal_head(current), dim=1, eps=1e-6)
        return {
            "normals": normals,
            "foreground_logits": self.foreground_head(current),
            "camera_parameters": camera,
        }


def camera_matrices(parameters, image_hw):
    """Decode dimensionless pinhole parameters in the given image frame."""
    if (
        parameters.ndim != 2
        or parameters.shape[1] != 5
        or len(image_hw) != 2
        or min(image_hw) < 2
    ):
        raise ValueError(
            "Camera decoding requires B by 5 parameters and image dimensions"
        )

    height, width = image_hw
    focal = parameters[:, :2].clamp(math.log(0.1), math.log(10)).exp()
    batch = parameters.shape[0]
    intrinsics = parameters.new_zeros((batch, 3, 3))
    intrinsics[:, 0, 0] = focal[:, 0] * width
    intrinsics[:, 1, 1] = focal[:, 1] * height
    intrinsics[:, 0, 2] = parameters[:, 2] * (width - 1)
    intrinsics[:, 1, 2] = parameters[:, 3] * (height - 1)
    intrinsics[:, 0, 1] = parameters[:, 4] * width
    intrinsics[:, 2, 2] = 1
    return intrinsics


def normal_prediction_loss(prediction, targets):
    """Supervise visible normal directions, page support and camera calibration."""
    query = targets["query_xy_normalized"][:, None]
    sampled = F.grid_sample(
        prediction["normals"], query, align_corners=True, padding_mode="zeros"
    )[:, :, 0].transpose(1, 2)
    sampled = F.normalize(sampled, dim=-1, eps=1e-6)
    weight = targets["normal_weight"]
    cosine = (sampled * targets["normals"]).sum(dim=-1).clamp(-1, 1)
    normal_loss = ((1 - cosine) * weight).sum() / weight.sum().clamp_min(1)
    camera_loss = F.smooth_l1_loss(
        prediction["camera_parameters"], targets["camera_parameters"], beta=0.02
    )
    mask = F.interpolate(
        targets["foreground"],
        size=prediction["foreground_logits"].shape[-2:],
        mode="area",
    )
    foreground_loss = F.binary_cross_entropy_with_logits(
        prediction["foreground_logits"], mask
    )
    total = normal_loss + 0.5 * camera_loss + 0.2 * foreground_loss
    return total, {
        "normal_cosine_loss": normal_loss.detach(),
        "camera_loss": camera_loss.detach(),
        "foreground_loss": foreground_loss.detach(),
    }

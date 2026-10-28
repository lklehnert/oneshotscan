"""Spatial surface prediction with dilated residual and pyramid features."""

import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.dense_map import DenseMapConfig


class SurfaceConv(nn.Sequential):
    def __init__(self, source, destination, *, kernel=3, stride=1, dilation=1):
        super().__init__(
            nn.Conv2d(
                source,
                destination,
                kernel,
                stride=stride,
                padding=(kernel // 2) * dilation,
                dilation=dilation,
                bias=False,
            ),
            nn.GroupNorm(8, destination),
            nn.SiLU(),
        )


class SurfaceResidual(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.first = SurfaceConv(channels, channels, dilation=dilation)
        self.second = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                3,
                padding=dilation,
                dilation=dilation,
                bias=False,
            ),
            nn.GroupNorm(8, channels),
        )

    def forward(self, features):
        return F.silu(features + self.second(self.first(features)))


class DilatedSurfaceMap(nn.Module):
    """Retain spatial features for material-aligned 2D/3D predictions.

    Dilated convolutions aggregate context at one-eighth input resolution.
    Independent heads regress source positions and relative surface shape.
    The scanner obtains output colors through geometric resampling.
    """

    def __init__(self, config=DenseMapConfig()):
        super().__init__()

        if config.attention_layers or config.attention_position != "none":
            raise ValueError("The dilated surface architecture has no attention")

        self.config = config
        width = config.base_channels
        channels = width * 4
        self.stem = nn.Sequential(
            SurfaceConv(
                6 if config.coordinate_channels else 4,
                width,
                kernel=5,
                stride=2,
            ),
            SurfaceConv(width, width * 2, kernel=5, stride=2),
            SurfaceConv(width * 2, channels, stride=2),
        )
        self.context = nn.Sequential(
            *[SurfaceResidual(channels, dilation) for dilation in (1, 2, 4, 1, 2, 4)]
        )
        self.pyramid = nn.ModuleList(
            [
                nn.Sequential(
                    SurfaceConv(channels, width, dilation=dilation),
                    SurfaceConv(width, width, dilation=dilation),
                )
                for dilation in (1, 2, 4, 8, 16)
            ]
        )
        self.fuse = SurfaceConv(channels + width * 5, channels, kernel=1)
        self.position_head = nn.Sequential(
            SurfaceConv(channels, width * 2),
            SurfaceConv(width * 2, width),
            nn.Conv2d(width, 2, 1),
        )
        self.surface_head = nn.Sequential(
            SurfaceConv(channels, width * 2),
            SurfaceConv(width * 2, width),
            nn.Conv2d(width, 3, 1),
        )
        row, column = torch.meshgrid(
            torch.linspace(0, 1, config.grid_rows),
            torch.linspace(0, 1, config.grid_cols),
            indexing="ij",
        )
        self.register_buffer("material", torch.stack((column, row))[None])
        row, column = torch.meshgrid(
            torch.linspace(0, 1, config.input_size),
            torch.linspace(0, 1, config.input_size),
            indexing="ij",
        )
        self.register_buffer("input_coordinates", torch.stack((column, row))[None])

        for head in (self.position_head[-1], self.surface_head[-1]):
            nn.init.normal_(head.weight, std=0.0001)
            nn.init.zeros_(head.bias)

    def describe_mapping(self):
        return {
            "architecture": "dilated spatial encoder with separate 2D/3D heads",
            "coordinate_query_model_used": False,
            "global_image_vector_used": False,
            "coordinate_positional_encoding_used": False,
            "coordinate_channels": self.config.coordinate_channels,
            "feature_stride": 8,
            "dilation_pyramid": [1, 2, 4, 8, 16],
            "prediction_grid_hw": list(self.config.grid_hw),
            "geometry_prediction_only": True,
            "annotation_inputs_used": False,
        }

    def spatial_features(self, rgb, mask):
        if (
            rgb.ndim != 4
            or rgb.shape[1:] != (3, self.config.input_size, self.config.input_size)
            or mask.shape != (rgb.shape[0], 1, *rgb.shape[-2:])
        ):
            raise ValueError(
                "Dilated surface prediction needs configured RGB and B1HW mask"
            )

        support = (mask > 0.5).to(rgb.dtype)
        inputs = [rgb * support, support]

        if self.config.coordinate_channels:
            inputs.append(self.input_coordinates * support)

        features = self.context(self.stem(torch.cat(inputs, dim=1)))
        features = self.fuse(
            torch.cat(
                [features, *[branch(features) for branch in self.pyramid]],
                dim=1,
            )
        )
        return F.interpolate(
            features,
            size=self.config.grid_hw,
            mode="bilinear",
            align_corners=True,
        )

    def predict_field(self, rgb, mask):
        features = self.spatial_features(rgb, mask)
        xy = self.material + self.config.maximum_displacement * torch.tanh(
            self.position_head(features)
        )
        shape = torch.tanh(self.surface_head(features))
        return torch.cat((xy, shape), dim=1)

    def training_predictions(self, rgb, mask):
        return [self.predict_field(rgb, mask)]

    def forward(self, rgb, mask):
        field = self.predict_field(rgb, mask)
        return field[:, :2], field[:, 2:]

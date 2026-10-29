"""Direct image-to-sampling-map U-Net with spatial skip connections."""

from dataclasses import asdict, dataclass
import math
from pathlib import Path

import torch
from torch import nn

from oneshotscan.geometry.latent_query import sample_latent_field


@dataclass(frozen=True)
class DenseMapConfig:
    input_size: int = 512
    grid_rows: int = 89
    grid_cols: int = 61
    base_channels: int = 32
    maximum_displacement: float = 0.5
    attention_layers: int = 0
    attention_position: str = "none"
    coordinate_channels: bool = False

    def __post_init__(self):
        dimensions = (
            self.input_size,
            self.grid_rows,
            self.grid_cols,
            self.base_channels,
        )

        if (
            any(type(value) is not int for value in dimensions)
            or self.input_size % 32
            or not 128 <= self.input_size <= 1024
            or not 3 <= self.grid_rows <= 257
            or not 3 <= self.grid_cols <= 257
            or self.base_channels not in {16, 24, 32, 48, 64}
            or type(self.maximum_displacement) not in {float, int}
            or not math.isfinite(self.maximum_displacement)
            or not 0 < self.maximum_displacement <= 1
            or type(self.attention_layers) is not int
            or not 0 <= self.attention_layers <= 6
            or self.attention_position not in {"none", "xy"}
            or (self.attention_layers == 0 and self.attention_position != "none")
            or type(self.coordinate_channels) is not bool
        ):
            raise ValueError("Invalid direct sampling-map configuration")

    @property
    def grid_hw(self):
        return self.grid_rows, self.grid_cols


class MapBlock(nn.Module):
    def __init__(self, input_channels, output_channels, *, stride=1, dilation=1):
        super().__init__()
        self.path = nn.Sequential(
            nn.Conv2d(
                input_channels,
                output_channels,
                3,
                stride=stride,
                padding=dilation,
                dilation=dilation,
                bias=False,
            ),
            nn.GroupNorm(8, output_channels),
            nn.SiLU(),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, output_channels),
        )
        self.skip = (
            nn.Identity()
            if input_channels == output_channels and stride == 1
            else nn.Conv2d(
                input_channels, output_channels, 1, stride=stride, bias=False
            )
        )
        self.activation = nn.SiLU()

    def forward(self, features):
        return self.activation(self.path(features) + self.skip(features))


class MapDecoder(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        self.upsample = nn.Sequential(
            nn.Conv2d(input_channels, 4 * output_channels, 1),
            nn.PixelShuffle(2),
        )
        self.fuse = MapBlock(2 * output_channels, output_channels)

    def forward(self, features, skip):
        return self.fuse(torch.cat((self.upsample(features), skip), dim=1))


class DenseBackwardUNet(nn.Module):
    """Predict a source-coordinate field using a spatial encoder and decoder.

    Pixel unshuffle retains all input samples at the first resolution change.
    Learned upsampling avoids bilinear-resize CUDA gradients. The final field
    interpolation evaluates the predicted map on a fixed material mesh; the
    network itself receives only masked RGB and the predicted foreground mask.
    """

    def __init__(self, config=DenseMapConfig()):
        super().__init__()
        self.config = config
        channels = tuple(config.base_channels * factor for factor in (1, 2, 4, 6, 8))
        packed_channels = 24 if config.coordinate_channels else 16
        self.stem = nn.Sequential(
            nn.PixelUnshuffle(2), MapBlock(packed_channels, channels[0])
        )
        row, column = torch.meshgrid(
            torch.linspace(-1, 1, config.input_size),
            torch.linspace(-1, 1, config.input_size),
            indexing="ij",
        )
        self.register_buffer(
            "input_coordinates", torch.stack((column, row))[None], persistent=False
        )
        self.downsample = nn.ModuleList(
            MapBlock(first, second, stride=2)
            for first, second in zip(channels[:-1], channels[1:])
        )
        self.context = nn.Sequential(
            MapBlock(channels[-1], channels[-1], dilation=2),
            MapBlock(channels[-1], channels[-1], dilation=4),
        )
        self.global_context = nn.Identity()

        if config.attention_layers:
            from oneshotscan.geometry.spatial_attention import SpatialGlobalContext

            self.global_context = SpatialGlobalContext(
                channels[-1],
                config.input_size // 32,
                layers=config.attention_layers,
                position=config.attention_position,
            )

        self.decode = nn.ModuleList(
            MapDecoder(first, second)
            for first, second in zip(channels[:0:-1], channels[-2::-1])
        )
        self.field = nn.Conv2d(channels[0], 5, 3, padding=1)
        nn.init.zeros_(self.field.weight)
        nn.init.zeros_(self.field.bias)
        row, column = torch.meshgrid(
            torch.linspace(0, 1, config.grid_rows),
            torch.linspace(0, 1, config.grid_cols),
            indexing="ij",
        )
        self.register_buffer("material", torch.stack((column, row))[None])

    def describe_mapping(self):
        return {
            "architecture": "direct spatial U-Net sampling-map prediction",
            "refinement_iterations": 0,
            "rgb_encoder_evaluations": 1,
            "coordinate_query_model_used": False,
            "coordinate_positional_encoding_used": (
                self.config.coordinate_channels
                or self.config.attention_position != "none"
            ),
            "coordinate_channels": self.config.coordinate_channels,
            "global_spatial_attention_layers": self.config.attention_layers,
            "attention_position": self.config.attention_position,
            "global_image_vector_used": False,
            "spatial_skip_connections_used": True,
        }

    def spatial_features(self, rgb, mask):
        if not torch.jit.is_tracing() and (
            rgb.ndim != 4
            or tuple(rgb.shape[1:])
            != (3, self.config.input_size, self.config.input_size)
            or mask.shape != (rgb.shape[0], 1, *rgb.shape[-2:])
        ):
            raise ValueError("Direct sampling maps need configured RGB and B1HW mask")

        mask = (mask > 0.5).to(rgb.dtype)
        inputs = [rgb * mask, mask]

        if self.config.coordinate_channels:
            inputs.append(self.input_coordinates * mask)

        features = self.stem(torch.cat(inputs, dim=1))
        skips = [features]

        for downsample in self.downsample:
            features = downsample(features)
            skips.append(features)

        features = self.global_context(self.context(features))

        for decode, skip in zip(self.decode, reversed(skips[:-1])):
            features = decode(features, skip)

        return features

    def predict_field(self, rgb, mask):
        features = self.spatial_features(rgb, mask)
        locations = (
            self.material.flatten(2).transpose(1, 2).expand(rgb.shape[0], -1, -1)
        )
        field = sample_latent_field(self.field(features), locations)
        field = field.transpose(1, 2).reshape(rgb.shape[0], 5, *self.config.grid_hw)
        xy = self.material + self.config.maximum_displacement * torch.tanh(field[:, :2])
        shape = torch.tanh(field[:, 2:])

        return torch.cat((xy, shape), dim=1)

    def training_predictions(self, rgb, mask):
        return [self.predict_field(rgb, mask)]

    def forward(self, rgb, mask):
        field = self.predict_field(rgb, mask)
        return field[:, :2], field[:, 2:]


class DenseForwardUNet(DenseBackwardUNet):
    """Predict material coordinates at their corresponding image locations."""

    def __init__(self, config=DenseMapConfig()):
        super().__init__(config)
        self.field = nn.Sequential(
            nn.Conv2d(config.base_channels, 20, 3, padding=1),
            nn.PixelShuffle(2),
        )
        nn.init.zeros_(self.field[0].weight)
        nn.init.zeros_(self.field[0].bias)
        row, column = torch.meshgrid(
            torch.linspace(0, 1, config.input_size),
            torch.linspace(0, 1, config.input_size),
            indexing="ij",
        )
        self.register_buffer("image_coordinates", torch.stack((column, row))[None])

    def describe_mapping(self):
        return {
            **super().describe_mapping(),
            "architecture": "image-aligned spatial U-Net material-coordinate prediction",
            "classical_inversion_used": True,
        }

    def predict_field(self, rgb, mask):
        logits = self.field(self.spatial_features(rgb, mask))
        uv = self.image_coordinates + self.config.maximum_displacement * torch.tanh(
            logits[:, :2]
        )
        relative_shape = torch.tanh(logits[:, 2:])
        return torch.cat((uv, relative_shape), dim=1)


def save_dense_checkpoint(path, model, metadata):
    from oneshotscan.geometry.differential_map import DifferentialBackwardMap
    from oneshotscan.geometry.fold_regions import FoldRegionMap
    from oneshotscan.geometry.paper_attention import PaperAttentionMap
    from oneshotscan.geometry.dilated_surface import DilatedSurfaceMap
    from oneshotscan.geometry.joint_inverse import JointInverseMap
    from oneshotscan.geometry.spatial_correspondence import SpatialCorrespondenceMap

    formats = {
        SpatialCorrespondenceMap: "oneshotscan-spatial-correspondence-v1",
        DilatedSurfaceMap: "oneshotscan-dilated-surface-map-v1",
        DenseBackwardUNet: "oneshotscan-dense-backward-unet-v1",
        DenseForwardUNet: "oneshotscan-dense-forward-unet-v1",
        JointInverseMap: "oneshotscan-joint-inverse-map-v1",
        PaperAttentionMap: "oneshotscan-paper-attention-map-v1",
        FoldRegionMap: "oneshotscan-fold-region-map-v1",
        DifferentialBackwardMap: "oneshotscan-differential-map-v1",
    }
    checkpoint_format = formats.get(type(model))

    if checkpoint_format is None:
        raise ValueError("Unsupported geometric sampling-map architecture")

    torch.save(
        {
            "format": checkpoint_format,
            "config": asdict(model.config),
            "state_dict": model.state_dict(),
            "metadata": metadata,
        },
        Path(path),
    )


def load_dense_checkpoint(path):
    from oneshotscan.geometry.differential_map import (
        DifferentialBackwardMap,
        DifferentialMapConfig,
    )
    from oneshotscan.geometry.fold_regions import FoldRegionConfig, FoldRegionMap
    from oneshotscan.geometry.paper_attention import (
        PaperAttentionConfig,
        PaperAttentionMap,
    )

    payload = torch.load(path, map_location="cpu", weights_only=True)

    if payload.get("format") == "oneshotscan-progressive-map-v1":
        from oneshotscan.geometry.progressive_map import load_progressive_payload

        return load_progressive_payload(payload)

    if payload.get("format") == "oneshotscan-projective-map-v1":
        from oneshotscan.geometry.projective_map import load_projective_payload

        return load_projective_payload(payload)

    if payload.get("format") == "oneshotscan-line-conditioned-map-v1":
        from oneshotscan.geometry.line_conditioned import (
            load_line_conditioned_payload,
        )

        return load_line_conditioned_payload(payload)

    if payload.get("format") == "oneshotscan-straight-field-map-v1":
        from oneshotscan.geometry.straight_field import load_straight_field_payload

        return load_straight_field_payload(payload)

    if payload.get("format") == "oneshotscan-line-field-map-v1":
        from oneshotscan.geometry.line_field import load_line_field_payload

        return load_line_field_payload(payload)

    if payload.get("format") == "oneshotscan-local-correspondence-v1":
        from oneshotscan.geometry.local_correspondence import (
            load_local_correspondence_payload,
        )

        return load_local_correspondence_payload(payload)

    if payload.get("format") == "oneshotscan-rectified-rgb-residual-v1":
        from oneshotscan.geometry.rectified_residual import (
            load_rectified_residual_payload,
        )

        return load_rectified_residual_payload(payload)

    from oneshotscan.geometry.dilated_surface import DilatedSurfaceMap
    from oneshotscan.geometry.joint_inverse import JointInverseMap
    from oneshotscan.geometry.spatial_correspondence import (
        SpatialCorrespondenceConfig,
        SpatialCorrespondenceMap,
    )

    formats = {
        "oneshotscan-spatial-correspondence-v1": (
            SpatialCorrespondenceMap,
            SpatialCorrespondenceConfig,
        ),
        "oneshotscan-dilated-surface-map-v1": (DilatedSurfaceMap, DenseMapConfig),
        "oneshotscan-dense-backward-unet-v1": (DenseBackwardUNet, DenseMapConfig),
        "oneshotscan-dense-forward-unet-v1": (DenseForwardUNet, DenseMapConfig),
        "oneshotscan-joint-inverse-map-v1": (JointInverseMap, DenseMapConfig),
        "oneshotscan-paper-attention-map-v1": (PaperAttentionMap, PaperAttentionConfig),
        "oneshotscan-fold-region-map-v1": (FoldRegionMap, FoldRegionConfig),
        "oneshotscan-differential-map-v1": (
            DifferentialBackwardMap,
            DifferentialMapConfig,
        ),
    }
    constructors = formats.get(payload.get("format"))

    if constructors is None:
        raise ValueError("Unsupported geometric sampling-map checkpoint")

    model_type, config_type = constructors
    model = model_type(config_type(**payload["config"]))
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model, payload.get("metadata", {})

"""RGB inference of a complete 3D sheet and an uncalibrated camera.

There is no learned 2D mapping head. Source coordinates are obtained by projecting
all inferred 3D nodes through the jointly inferred central camera. The material
aspect ratio comes from the inferred surface's arc lengths.
"""

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


CAMERA_SHEET_SCHEMA = "oneshotscan-camera-sheet-geometry-v1"


@dataclass(frozen=True)
class CameraSheetConfig:
    image_edge: int = 640
    encoder_width: int = 32
    latent_width: int = 768
    decoder_width: int = 128
    grid_hw: tuple[int, int] = (89, 61)


def _groups(channels):
    return max(group for group in (1, 2, 4, 8) if channels % group == 0)


class ImageStage(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        groups = _groups(output_channels)
        self.down = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 5, stride=2, padding=2),
            nn.GroupNorm(groups, output_channels),
            nn.SiLU(),
        )
        self.residual = nn.Sequential(
            nn.Conv2d(output_channels, output_channels, 3, padding=1),
            nn.GroupNorm(groups, output_channels),
            nn.SiLU(),
            nn.Conv2d(output_channels, output_channels, 3, padding=1),
            nn.GroupNorm(groups, output_channels),
        )

    def forward(self, image):
        value = self.down(image)
        return F.silu(value + self.residual(value) * 0.5)


class MaterialStage(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        groups = _groups(output_channels)
        self.layers = nn.Sequential(
            nn.ConvTranspose2d(input_channels, output_channels, 4, stride=2, padding=1),
            nn.GroupNorm(groups, output_channels),
            nn.SiLU(),
            nn.Conv2d(output_channels, output_channels, 3, padding=1),
            nn.GroupNorm(groups, output_channels),
            nn.SiLU(),
        )

    def forward(self, material):
        return self.layers(material)


def _linear_weights(source_count, target_count):
    positions = torch.linspace(0, source_count - 1, target_count)
    lower = positions.floor().long().clamp(max=source_count - 2)
    fraction = positions - lower
    weights = torch.zeros(target_count, source_count)
    rows = torch.arange(target_count)
    weights[rows, lower] = 1 - fraction
    weights[rows, lower + 1] = fraction
    return weights


def surface_aspect(sheet):
    width = torch.linalg.vector_norm(torch.diff(sheet, dim=-1), dim=1).sum(-1).mean(-1)
    height = torch.linalg.vector_norm(torch.diff(sheet, dim=-2), dim=1).sum(-2).mean(-1)
    return width.clamp_min(1e-6) / height.clamp_min(1e-6)


def project_sheet_tensor(sheet, camera):
    homogeneous = torch.einsum("bij,bjhw->bihw", camera[:, :, :3], sheet)
    homogeneous = homogeneous + camera[:, :, 3, None, None]
    depth = homogeneous[:, 2]
    grid = homogeneous[:, :2] / depth[:, None].clamp_min(0.05)
    return grid, depth


class CameraSheetNet(nn.Module):
    def __init__(self, config=CameraSheetConfig()):
        super().__init__()
        self.config = config

        if (
            type(config.image_edge) is not int
            or config.image_edge < 64
            or config.image_edge % 64
            or type(config.encoder_width) is not int
            or config.encoder_width < 4
            or config.encoder_width % 4
            or type(config.latent_width) is not int
            or config.latent_width < 32
            or type(config.decoder_width) is not int
            or config.decoder_width < 8
            or config.decoder_width % 8
            or len(config.grid_hw) != 2
            or any(type(value) is not int or value < 2 for value in config.grid_hw)
        ):
            raise ValueError(
                "A valid camera-sheet encoder, decoder and grid are required"
            )

        channels = [config.encoder_width * multiple for multiple in (1, 2, 3, 5, 6, 8)]
        stages = []
        previous = 3

        for output_channels in channels:
            stages.append(ImageStage(previous, output_channels))
            previous = output_channels

        self.encoder = nn.Sequential(*stages)
        feature_count = channels[-1] * (config.image_edge // 64) ** 2
        self.global_shape = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feature_count, config.latent_width),
            nn.LayerNorm(config.latent_width),
            nn.SiLU(),
            nn.Linear(config.latent_width, config.latent_width),
            nn.SiLU(),
        )
        self.material_seed = nn.Linear(
            config.latent_width, config.decoder_width * 12 * 8
        )
        decoder_channels = [
            config.decoder_width,
            max(16, config.decoder_width // 2),
            max(16, config.decoder_width // 4),
            max(16, config.decoder_width // 8),
        ]
        self.material_decoder = nn.Sequential(
            *[
                MaterialStage(first, second)
                for first, second in zip(
                    decoder_channels[:-1], decoder_channels[1:], strict=True
                )
            ]
        )
        self.sheet_head = nn.Conv2d(decoder_channels[-1], 3, 3, padding=1)
        self.height_head = nn.Linear(config.latent_width, 1)
        self.camera_head = nn.Linear(config.latent_width, 11)
        self.register_buffer("row_weights", _linear_weights(96, config.grid_hw[0]))
        self.register_buffer("column_weights", _linear_weights(64, config.grid_hw[1]))
        y, x = torch.meshgrid(
            torch.linspace(-0.5, 0.5, config.grid_hw[0]),
            torch.linspace(-0.5, 0.5, config.grid_hw[1]),
            indexing="ij",
        )
        self.register_buffer("base_x", x.contiguous())
        self.register_buffer("base_y", y.contiguous())
        self.register_buffer(
            "base_camera",
            torch.tensor([1.5, 0, 0, 0, 0, 1.5, 0, 0, 0, 0, 0]),
        )

        for head in (self.sheet_head, self.height_head, self.camera_head):
            nn.init.normal_(head.weight, std=0.001)
            nn.init.zeros_(head.bias)

    def configuration(self):
        return asdict(self.config)

    def forward(self, image):
        if (
            image.ndim != 4
            or image.shape[1] != 3
            or image.shape[-2:] != (self.config.image_edge, self.config.image_edge)
        ):
            raise ValueError("The configured square RGB analysis frame is required")

        encoded = self.encoder(image)
        latent = self.global_shape(encoded)
        seed = self.material_seed(latent).reshape(
            image.shape[0], self.config.decoder_width, 12, 8
        )
        features = self.material_decoder(seed)
        residual = self.sheet_head(features)
        residual = torch.matmul(self.row_weights, residual)
        residual = torch.matmul(residual, self.column_weights.T)
        height = self.height_head(latent).clamp(-3, 3).exp()
        base = torch.stack(
            (
                self.base_x.expand(image.shape[0], -1, -1),
                self.base_y[None] * height[:, :, None],
                torch.zeros_like(self.base_x).expand(image.shape[0], -1, -1),
            ),
            dim=1,
        )
        sheet = base + 0.25 * residual
        sheet = sheet - sheet.mean(dim=(-2, -1), keepdim=True)
        width = (
            torch.linalg.vector_norm(torch.diff(sheet, dim=-1), dim=1).sum(-1).mean(-1)
        )
        sheet = sheet / width[:, None, None, None].clamp_min(1e-4)
        camera_parameters = self.base_camera + self.camera_head(latent)
        camera = torch.cat(
            (camera_parameters, torch.ones_like(camera_parameters[:, :1])), dim=1
        ).reshape(-1, 3, 4)
        grid, depth = project_sheet_tensor(sheet, camera)
        return {
            "sheet": sheet,
            "camera": camera,
            "grid": grid,
            "depth": depth,
            "log_aspect": surface_aspect(sheet).log(),
        }

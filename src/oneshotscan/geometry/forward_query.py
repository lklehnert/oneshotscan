"""Task-trained image-to-paper queries with cached image and boundary encoders."""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from oneshotscan.geometry.latent_query import PageEncoder, sample_latent_field


SCHEMA = "oneshotscan-image-to-paper-query-v1"


@dataclass(frozen=True)
class ForwardQueryConfig:
    input_size: int = 256
    boundary_latent: int = 32
    image_latent: int = 512
    hidden: int = 128
    fourier_bands: int = 4
    local_channels: int = 24
    image_backbone: str = "residual"

    def __post_init__(self):
        dimensions = (
            self.boundary_latent,
            self.image_latent,
            self.hidden,
            self.fourier_bands,
            self.local_channels,
        )

        if (
            self.input_size not in (128, 256, 384, 512)
            or any(type(value) is not int or value < 1 for value in dimensions)
            or self.boundary_latent > 128
            or not self.boundary_latent < self.image_latent <= 2048
            or self.hidden > 256
            or self.fourier_bands > 8
            or self.local_channels > 128
            or self.image_backbone not in {"depthwise", "residual"}
        ):
            raise ValueError("Invalid forward-query dimensions or image backbone")


class ImageToPaperNet(nn.Module):
    """Inputs and local feature lookups both use normalized IMAGE coordinates.

    Both encoder vectors are optimized through UV/relative-shape supervision.
    The image encoder has the larger vector; there is no autoencoder objective.
    """

    def __init__(self, config=ForwardQueryConfig()):
        super().__init__()
        self.config = config
        self.boundary_encoder = PageEncoder(
            1, (8, 16, 24, 32), config.boundary_latent, config.input_size
        )
        self.image_encoder = PageEncoder(
            3,
            (16, 24, 48, 96),
            config.image_latent,
            config.input_size,
            residual=config.image_backbone == "residual",
        )
        self.condition = nn.Linear(
            config.boundary_latent + config.image_latent, config.hidden
        )
        self.local_projection = nn.Sequential(
            nn.Conv2d(96, config.local_channels, 1), nn.ReLU6()
        )
        self.local_condition = nn.Linear(config.local_channels, config.hidden)
        self.coordinate = nn.Linear(2 + 4 * config.fourier_bands, config.hidden)
        self.decoder = nn.Sequential(
            nn.ReLU6(),
            nn.Linear(config.hidden, config.hidden),
            nn.ReLU6(),
            nn.Linear(config.hidden, config.hidden),
            nn.ReLU6(),
            nn.Linear(config.hidden, 5),
        )
        self.register_buffer(
            "frequencies",
            torch.pi * 2.0 ** torch.arange(config.fourier_bands),
            persistent=False,
        )
        nn.init.normal_(self.decoder[-1].weight, std=0.001)
        nn.init.zeros_(self.decoder[-1].bias)

    def encode(self, rgb, mask):
        if not torch.jit.is_tracing() and (
            rgb.ndim != 4
            or tuple(rgb.shape[1:])
            != (3, self.config.input_size, self.config.input_size)
            or mask.shape != (rgb.shape[0], 1, *rgb.shape[2:])
        ):
            raise ValueError("Forward encoders need configured RGB and B1HW mask")

        mask = (mask > 0.5).to(rgb.dtype)
        boundary = self.boundary_encoder(mask)
        appearance, spatial = self.image_encoder(rgb * mask, return_spatial=True)
        condition = self.condition(torch.cat((boundary, appearance), dim=-1))
        return condition, self.local_projection(spatial)

    def decode(self, encoding, image_xy):
        condition, local = encoding

        if not torch.jit.is_tracing() and (
            image_xy.ndim != 3
            or image_xy.shape[-1] != 2
            or image_xy.shape[0] not in (1, condition.shape[0])
            or not torch.isfinite(image_xy).all()
            or ((image_xy < 0) | (image_xy > 1)).any()
        ):
            raise ValueError("IMAGE queries must be finite BQ2 coordinates in [0, 1]")

        phase = (2 * image_xy - 1)[..., None] * self.frequencies
        coordinates = torch.cat(
            (image_xy, torch.sin(phase).flatten(-2), torch.cos(phase).flatten(-2)), -1
        )
        feature = self.coordinate(coordinates) + condition[:, None]
        feature = feature + self.local_condition(sample_latent_field(local, image_xy))
        prediction = self.decoder(feature)
        paper_uv = (image_xy + 0.5 * torch.tanh(prediction[..., :2])).clamp(0, 1)
        return paper_uv, prediction[..., 2:]

    def forward(self, rgb, mask, image_xy):
        return self.decode(self.encode(rgb, mask), image_xy)

    def query_chunks(self, rgb, mask, image_xy, *, chunk_size=2048):
        if type(chunk_size) is not int or chunk_size < 1 or image_xy.shape[1] < 1:
            raise ValueError("Query chunks need a positive size and nonempty queries")

        encoding = self.encode(rgb, mask)
        decoded = [
            self.decode(encoding, part) for part in image_xy.split(chunk_size, 1)
        ]
        uv = torch.cat([item[0] for item in decoded], 1)
        shape = torch.cat([item[1] for item in decoded], 1)
        return uv, shape


def save_forward_checkpoint(path, model, metadata):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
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


def load_forward_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if checkpoint.get("schema") != SCHEMA:
        raise ValueError(
            "Expected IMAGE-to-PAPER checkpoint; backward queries cannot load"
        )

    model = ImageToPaperNet(ForwardQueryConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint["metadata"]

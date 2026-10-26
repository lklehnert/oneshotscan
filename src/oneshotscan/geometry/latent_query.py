"""Experimental continuous page coordinates from two jointly trained encoders."""

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.compact_grid import GridBlock, prepare_page, transform_points


SCHEMA = "oneshotscan-dual-encoder-query-v1"


@dataclass(frozen=True)
class QueryConfig:
    input_size: int = 256
    boundary_latent: int = 32
    image_latent: int = 512
    hidden: int = 128
    fourier_bands: int = 4
    grid_rows: int = 89
    grid_cols: int = 61
    local_context: bool = False
    local_channels: int = 24
    image_backbone: str = "depthwise"

    def __post_init__(self):
        dimensions = (
            self.boundary_latent,
            self.image_latent,
            self.hidden,
            self.fourier_bands,
            self.grid_rows,
            self.grid_cols,
            self.local_channels,
        )

        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 1
            for value in dimensions
        ):
            raise ValueError("Query dimensions must be positive integers")

        if self.input_size not in (128, 256, 384, 512):
            raise ValueError("Query input size must be 128, 256, 384 or 512")

        if not 3 <= self.grid_rows <= 257 or not 3 <= self.grid_cols <= 257:
            raise ValueError("Output lattice dimensions must be from 3 through 257")

        if not isinstance(self.local_context, bool) or self.local_channels > 128:
            raise ValueError(
                "Local context requires a boolean flag and at most 128 channels"
            )

        if self.image_backbone not in ("depthwise", "residual"):
            raise ValueError("Image backbone must be depthwise or residual")

        if self.fourier_bands > 8:
            raise ValueError("At most eight coordinate frequency bands are supported")

    @property
    def grid_hw(self):
        return self.grid_rows, self.grid_cols

    def to_dict(self):
        return asdict(self)


class ResidualImageBlock(nn.Module):
    """Spend the image-encoder budget on spatial feature extraction."""

    def __init__(self, input_channels, output_channels, stride=1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, stride=stride, padding=1),
            nn.ReLU6(),
            nn.Conv2d(output_channels, output_channels, 3, padding=1),
        )
        self.skip = (
            nn.Identity()
            if input_channels == output_channels and stride == 1
            else nn.Conv2d(
                input_channels, output_channels, 1, stride=stride, bias=False
            )
        )

    def forward(self, image):
        return F.relu6(self.features(image) + self.skip(image))


class PageEncoder(nn.Module):
    """Retain sixteen spatial regions in a compact task-specific vector."""

    def __init__(
        self, input_channels, widths, latent_size, input_size, *, residual=False
    ):
        super().__init__()
        blocks = []
        previous = input_channels
        block = ResidualImageBlock if residual else GridBlock

        for width in widths:
            blocks.append(block(previous, width, stride=2))
            previous = width

        self.blocks = nn.Sequential(*blocks)
        self.context = nn.Sequential(
            block(previous, previous), block(previous, previous)
        )
        self.pool = nn.AvgPool2d(input_size // 64)
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(previous * 16, latent_size),
            nn.ReLU6(),
        )

    def forward(self, image, *, return_spatial=False):
        spatial = self.context(self.blocks(image))
        vector = self.projection(self.pool(spatial))

        if return_spatial:
            return vector, spatial

        return vector


def material_queries(shape, *, device=None, dtype=torch.float32):
    rows, columns = shape

    if rows < 2 or columns < 2:
        raise ValueError("Material query lattices need at least two rows and columns")

    row, column = torch.meshgrid(
        torch.linspace(0, 1, rows, device=device, dtype=dtype),
        torch.linspace(0, 1, columns, device=device, dtype=dtype),
        indexing="ij",
    )
    return torch.stack((column, row), dim=-1).reshape(1, -1, 2)


def sample_latent_field(field, uv):
    """Bilinear query features using deterministic gathers on CPU and CUDA."""
    batch, channels, height, width = field.shape
    queries = uv.expand(batch, -1, -1)
    pixels = queries * queries.new_tensor([width - 1, height - 1])
    lower = pixels.floor().long()
    upper_x = (lower[..., 0] + 1).clamp_max(width - 1)
    upper_y = (lower[..., 1] + 1).clamp_max(height - 1)
    fraction = pixels - lower.to(pixels.dtype)
    flat = field.flatten(2)
    result = field.new_zeros(batch, channels, queries.shape[1])

    for x, weight_x in (
        (lower[..., 0], 1 - fraction[..., 0]),
        (upper_x, fraction[..., 0]),
    ):
        for y, weight_y in (
            (lower[..., 1], 1 - fraction[..., 1]),
            (upper_y, fraction[..., 1]),
        ):
            index = (y * width + x)[:, None].expand(-1, channels, -1)
            result = result + flat.gather(2, index) * (weight_x * weight_y)[:, None]

    return result.transpose(1, 2)


class DualEncoderQueryNet(nn.Module):
    """Encode boundary and masked RGB once, then decode batches of UV queries.

    The two encoders receive geometry supervision together with the query head.
    There is no image-reconstruction objective or document-image output.
    """

    def __init__(self, config=QueryConfig()):
        super().__init__()
        self.config = config
        self.boundary_encoder = PageEncoder(
            1,
            (8, 16, 24, 32),
            config.boundary_latent,
            config.input_size,
        )
        self.image_encoder = PageEncoder(
            3,
            (16, 24, 48, 96),
            config.image_latent,
            config.input_size,
            residual=config.image_backbone == "residual",
        )
        self.condition = nn.Linear(
            config.boundary_latent + config.image_latent,
            config.hidden,
        )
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
        self.local_projection = None
        self.local_condition = None

        if config.local_context:
            self.local_projection = nn.Sequential(
                nn.Conv2d(96, config.local_channels, 1), nn.ReLU6()
            )
            self.local_condition = nn.Linear(config.local_channels, config.hidden)
            nn.init.normal_(self.local_condition.weight, std=0.001)
            nn.init.zeros_(self.local_condition.bias)

    def encode(self, image):
        expected = (4, self.config.input_size, self.config.input_size)

        if not torch.jit.is_tracing() and (
            image.ndim != 4 or tuple(image.shape[1:]) != expected
        ):
            raise ValueError("Query encoder needs configured NCHW RGB plus page mask")

        mask = image[:, 3:4].clamp(0, 1)
        boundary = self.boundary_encoder(mask)
        appearance = self.image_encoder(
            image[:, :3] * mask, return_spatial=self.config.local_context
        )

        if self.config.local_context:
            vector, spatial = appearance
            condition = self.condition(torch.cat((boundary, vector), dim=-1))
            return condition, self.local_projection(spatial)

        return self.condition(torch.cat((boundary, appearance), dim=-1))

    def decode(self, condition, uv):
        local = None

        if self.config.local_context:
            condition, local = condition

        if not torch.jit.is_tracing():
            if (
                uv.ndim != 3
                or uv.shape[-1] != 2
                or uv.shape[0] not in (1, condition.shape[0])
            ):
                raise ValueError("Queries must have shape (one or batch, count, xy)")

            if not torch.isfinite(uv).all() or ((uv < 0) | (uv > 1)).any():
                raise ValueError("Material queries must be finite and inside [0, 1]")

        phase = (2 * uv - 1)[..., None] * self.frequencies
        coordinates = torch.cat(
            (uv, torch.sin(phase).flatten(-2), torch.cos(phase).flatten(-2)),
            dim=-1,
        )
        feature = self.coordinate(coordinates) + condition[:, None]

        if local is not None:
            feature = feature + self.local_condition(sample_latent_field(local, uv))

        prediction = self.decoder(feature)
        xy = uv + 0.35 * torch.tanh(prediction[..., :2])
        return xy, prediction[..., 2:]

    def forward(self, image, uv=None):
        condition = self.encode(image)

        if uv is not None:
            return self.decode(condition, uv)

        queries = material_queries(self.config.grid_hw, device=image.device)
        xy, shape = self.decode(condition, queries)
        rows, columns = self.config.grid_hw
        return (
            xy.transpose(1, 2).reshape(-1, 2, rows, columns),
            shape.transpose(1, 2).reshape(-1, 3, rows, columns),
        )

    def query_chunks(self, image, uv, *, chunk_size=2048):
        if (
            not isinstance(chunk_size, int)
            or isinstance(chunk_size, bool)
            or chunk_size < 1
        ):
            raise ValueError("Query chunk size must be a positive integer")

        condition = self.encode(image)
        decoded = [self.decode(condition, part) for part in uv.split(chunk_size, dim=1)]

        if not decoded:
            raise ValueError("At least one coordinate query is required")

        return tuple(torch.cat(values, dim=1) for values in zip(*decoded, strict=True))


def save_query_checkpoint(path, model, metadata):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "schema": SCHEMA,
            "config": model.config.to_dict(),
            "state_dict": model.state_dict(),
            "metadata": metadata,
        },
        temporary,
    )
    temporary.replace(path)


def load_query_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if checkpoint.get("schema") != SCHEMA:
        raise ValueError("Expected a jointly trained dual-encoder query checkpoint")

    model = DualEncoderQueryNet(QueryConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint["metadata"]


class QueryGridPredictor:
    def __init__(self, checkpoint, *, device="cpu"):
        self.model, self.metadata = load_query_checkpoint(checkpoint)
        self.model.to(device).eval()
        self.device = torch.device(device)
        self.checkpoint_sha256 = hashlib.sha256(
            Path(checkpoint).read_bytes()
        ).hexdigest()

    def predict(self, photo, boundary, aspect_ratio):
        if not np.isfinite(aspect_ratio) or aspect_ratio <= 0:
            raise ValueError("Grid prediction needs a positive aspect ratio")

        prepared, homography = prepare_page(
            photo,
            boundary,
            input_size=self.model.config.input_size,
        )
        tensor = torch.from_numpy(prepared.transpose(2, 0, 1).copy())[None].to(
            self.device
        )
        uv = material_queries(self.model.config.grid_hw, device=self.device)

        with torch.inference_mode():
            xy, shape = self.model.query_chunks(tensor, uv)

        rows, columns = self.model.config.grid_hw
        native = transform_points(
            xy[0].cpu().numpy().reshape(rows, columns, 2), homography
        )
        geometry = shape[0].cpu().numpy().reshape(rows, columns, 3)

        if not np.isfinite(native).all() or not np.isfinite(geometry).all():
            raise ValueError("Coordinate-query prediction returned nonfinite geometry")

        return {
            "xy": native,
            "shape_canonical": geometry,
            "checkpoint_sha256": self.checkpoint_sha256,
            "source": "joint boundary/image encoders with batched material queries",
            "inference_inputs": ["ordinary RGB", "predicted RGB page boundary"],
            "shape_frame": "learned material axes; relative scale; not camera XYZ",
        }

"""Masked photographic pretraining and an independent RGB-to-chart transformer."""

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class MaskedPageConfig:
    input_edge: int = 512
    patch_edge: int = 16
    width: int = 192
    encoder_depth: int = 6
    heads: int = 6
    chart_depth: int = 3
    reconstruction_width: int = 128
    reconstruction_depth: int = 2
    grid_rows: int = 89
    grid_cols: int = 61

    def __post_init__(self):
        dimensions = tuple(asdict(self).values())

        if any(type(value) is not int or value < 1 for value in dimensions):
            raise ValueError("Transformer dimensions must be positive integers")

        if (
            self.input_edge % self.patch_edge
            or self.input_edge < self.patch_edge * 2
            or self.width % self.heads
            or self.width % 4
            or self.reconstruction_width % 4
            or any(size < 9 or size % 4 != 1 for size in self.grid_hw)
        ):
            raise ValueError("Incompatible patch, attention or material-grid sizes")

    @property
    def grid_hw(self):
        return self.grid_rows, self.grid_cols

    @property
    def patch_count(self):
        return (self.input_edge // self.patch_edge) ** 2


def positional_embedding(rows, columns, width):
    if width % 4:
        raise ValueError("Two-dimensional sine-cosine features need a multiple of four")

    y, x = torch.meshgrid(
        torch.arange(rows, dtype=torch.float32),
        torch.arange(columns, dtype=torch.float32),
        indexing="ij",
    )
    frequency = 10000 ** (-torch.arange(width // 4) / (width // 4))
    phase_x = x.flatten()[:, None] * frequency
    phase_y = y.flatten()[:, None] * frequency
    return torch.cat(
        (phase_x.sin(), phase_x.cos(), phase_y.sin(), phase_y.cos()), dim=-1
    )[None]


def patchify(image, patch_edge):
    batch, channels, height, width = image.shape

    if height % patch_edge or width % patch_edge:
        raise ValueError("The photographic frame must contain whole patches")

    rows = height // patch_edge
    columns = width // patch_edge
    blocks = image.reshape(batch, channels, rows, patch_edge, columns, patch_edge)
    return blocks.permute(0, 2, 4, 3, 5, 1).reshape(
        batch, rows * columns, patch_edge * patch_edge * channels
    )


def unpatchify(patches, patch_edge, image_hw):
    rows = image_hw[0] // patch_edge
    columns = image_hw[1] // patch_edge
    channels = patches.shape[-1] // (patch_edge * patch_edge)

    if patches.shape[1] != rows * columns:
        raise ValueError("Patch sequence does not match the reconstruction frame")

    blocks = patches.reshape(
        patches.shape[0], rows, columns, patch_edge, patch_edge, channels
    )
    return blocks.permute(0, 5, 1, 3, 2, 4).reshape(
        patches.shape[0], channels, *image_hw
    )


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, width * 2)
        self.output = nn.Linear(width, width)

    def forward(self, query, context):
        batch, count, width = query.shape
        q = self.query(query).reshape(batch, count, self.heads, self.head_width)
        kv = self.key_value(context).reshape(
            batch, context.shape[1], 2, self.heads, self.head_width
        )
        key, value = kv.unbind(dim=2)
        attended = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            dropout_p=0.0,
        )
        return self.output(attended.transpose(1, 2).reshape(batch, count, width))


class TransformerBlock(nn.Module):
    def __init__(self, width, heads, *, cross_attention=False):
        super().__init__()
        self.input_norm = nn.LayerNorm(width)
        self.attention = Attention(width, heads)
        self.context_norm = nn.LayerNorm(width) if cross_attention else None
        self.cross_norm = nn.LayerNorm(width) if cross_attention else None
        self.cross_attention = Attention(width, heads) if cross_attention else None
        self.output_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width)
        )

    def forward(self, tokens, context=None):
        normalized = self.input_norm(tokens)
        tokens = tokens + self.attention(normalized, normalized)

        if self.cross_attention is not None:
            tokens = tokens + self.cross_attention(
                self.cross_norm(tokens), self.context_norm(context)
            )

        return tokens + self.mlp(self.output_norm(tokens))


class PhotographicEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.patch_embedding = nn.Conv2d(
            3, config.width, config.patch_edge, stride=config.patch_edge
        )
        side = config.input_edge // config.patch_edge
        self.register_buffer(
            "positions", positional_embedding(side, side, config.width)
        )
        self.blocks = nn.ModuleList(
            TransformerBlock(config.width, config.heads)
            for _ in range(config.encoder_depth)
        )
        self.norm = nn.LayerNorm(config.width)

    def forward(self, image, visible_indices=None):
        edge = self.config.input_edge

        if image.ndim != 4 or image.shape[1:] != (3, edge, edge):
            raise ValueError("The encoder accepts an RGB analysis frame only")

        tokens = self.patch_embedding(image * 2 - 1).flatten(2).transpose(1, 2)
        tokens = tokens + self.positions

        if visible_indices is not None:
            tokens = torch.gather(
                tokens,
                1,
                visible_indices[..., None].expand(-1, -1, self.config.width),
            )

        for block in self.blocks:
            tokens = block(tokens)

        return self.norm(tokens)


class MaskedPagePretrainer(nn.Module):
    """Reconstruct masked input patches during training; never produces a scan."""

    def __init__(self, config=None):
        super().__init__()
        self.config = config or MaskedPageConfig()
        config = self.config
        self.encoder = PhotographicEncoder(config)
        self.decoder_projection = nn.Linear(config.width, config.reconstruction_width)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.reconstruction_width))
        side = config.input_edge // config.patch_edge
        self.register_buffer(
            "decoder_positions",
            positional_embedding(side, side, config.reconstruction_width),
        )
        self.decoder = nn.ModuleList(
            TransformerBlock(config.reconstruction_width, 4)
            for _ in range(config.reconstruction_depth)
        )
        self.norm = nn.LayerNorm(config.reconstruction_width)
        self.pixel_head = nn.Linear(
            config.reconstruction_width, config.patch_edge**2 * 3
        )

    def forward(self, image, *, generator=None, mask_ratio=0.75):
        if not 0 < mask_ratio < 1:
            raise ValueError(
                "Masked pretraining requires both visible and hidden patches"
            )

        count = self.config.patch_count
        visible_count = max(1, min(count - 1, round(count * (1 - mask_ratio))))
        order = torch.rand(image.shape[0], count, generator=generator).argsort(dim=1)
        visible = order[:, :visible_count].to(image.device)
        encoded = self.decoder_projection(self.encoder(image, visible))
        decoded = self.mask_token.expand(image.shape[0], count, -1).scatter(
            1, visible[..., None].expand(-1, -1, encoded.shape[-1]), encoded
        )
        decoded = decoded + self.decoder_positions

        for block in self.decoder:
            decoded = block(decoded)

        predicted = self.pixel_head(self.norm(decoded))
        mask = torch.ones(image.shape[0], count, device=image.device)
        mask.scatter_(1, visible, 0)
        return predicted, mask

    def loss(self, image, predicted, mask):
        target = patchify(image, self.config.patch_edge)
        mean = target.mean(dim=-1, keepdim=True)
        variance = target.var(dim=-1, keepdim=True, unbiased=False)
        normalized_target = (target - mean) / (variance + 1e-6).sqrt()
        error = (predicted - normalized_target).square().mean(dim=-1)
        return (error * mask).sum() / mask.sum()


class MaskedPageGeometry(nn.Module):
    """Decode complete material coordinates from globally attended RGB patches."""

    def __init__(self, config=None):
        super().__init__()
        self.config = config or MaskedPageConfig()
        config = self.config
        self.encoder = PhotographicEncoder(config)
        coarse_hw = tuple((size - 1) // 4 + 1 for size in config.grid_hw)
        self.material_tokens = nn.Parameter(
            torch.zeros(1, coarse_hw[0] * coarse_hw[1], config.width)
        )
        self.register_buffer(
            "material_positions", positional_embedding(*coarse_hw, config.width)
        )
        self.decoder = nn.ModuleList(
            TransformerBlock(config.width, config.heads, cross_attention=True)
            for _ in range(config.chart_depth)
        )
        self.norm = nn.LayerNorm(config.width)
        self.coarse_hw = coarse_hw
        self.material_upsample = nn.Sequential(
            nn.ConvTranspose2d(config.width, 64, 5, stride=4, padding=2),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
        )
        self.coordinate_head = nn.Conv2d(64, 2, 3, padding=1)
        self.aspect_head = nn.Sequential(
            nn.Linear(config.width, config.width),
            nn.GELU(),
            nn.Linear(config.width, 1),
        )
        nn.init.zeros_(self.coordinate_head.weight)
        nn.init.zeros_(self.coordinate_head.bias)
        nn.init.zeros_(self.aspect_head[-1].weight)
        nn.init.zeros_(self.aspect_head[-1].bias)
        v, u = torch.meshgrid(
            torch.linspace(0, 1, config.grid_rows),
            torch.linspace(0, 1, config.grid_cols),
            indexing="ij",
        )
        self.register_buffer("reference_chart", 0.15 + 0.7 * torch.stack((u, v))[None])

    def forward(self, image):
        encoded = self.encoder(image)
        tokens = (self.material_tokens + self.material_positions).expand(
            image.shape[0], -1, -1
        )

        for block in self.decoder:
            tokens = block(tokens, encoded)

        material = (
            self.norm(tokens)
            .transpose(1, 2)
            .reshape(image.shape[0], self.config.width, *self.coarse_hw)
        )
        coordinates = self.coordinate_head(self.material_upsample(material))
        aspect = self.aspect_head(encoded.mean(dim=1)).squeeze(-1)
        return self.reference_chart + coordinates, aspect


def geometry_checkpoint(model, identity, **training_state):
    return {
        "schema": "oneshotscan-masked-page-geometry-v1",
        "configuration": asdict(model.config),
        "state_dict": model.state_dict(),
        "identity": identity,
        **training_state,
    }


def load_masked_page_geometry(path, *, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)

    if payload.get("schema") != "oneshotscan-masked-page-geometry-v1":
        raise ValueError("Unsupported masked-page geometry checkpoint")

    model = MaskedPageGeometry(MaskedPageConfig(**payload["configuration"]))
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device).eval(), payload["identity"]


def transfer_photographic_encoder(model, checkpoint):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)

    if payload.get("schema") != "oneshotscan-masked-page-pretraining-v1":
        raise ValueError("Encoder transfer requires a masked-pretraining checkpoint")

    if payload["configuration"] != asdict(model.config):
        raise ValueError("Encoder and geometry configurations differ")

    model.encoder.load_state_dict(payload["encoder_state_dict"], strict=True)
    return payload["identity"]

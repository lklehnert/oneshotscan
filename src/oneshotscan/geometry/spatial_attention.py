"""Global attention over spatial geometry features without a pooled image vector."""

import torch
from torch import nn


class SpatialAttentionBlock(nn.Module):
    def __init__(self, channels, *, heads=4):
        super().__init__()
        self.heads = heads
        self.scale = (channels // heads) ** -0.5
        self.attention_norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.projection = nn.Linear(channels, channels)
        self.feedforward_norm = nn.LayerNorm(channels)
        self.feedforward = nn.Sequential(
            nn.Linear(channels, 4 * channels),
            nn.GELU(),
            nn.Linear(4 * channels, channels),
        )

    def forward(self, tokens, position):
        batch, count, channels = tokens.shape
        normalized = self.attention_norm(tokens)

        if position is not None:
            normalized = normalized + position

        query, key, value = (
            self.qkv(normalized)
            .reshape(batch, count, 3, self.heads, channels // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        probabilities = ((query @ key.transpose(-2, -1)) * self.scale).softmax(-1)
        context = (
            (probabilities @ value).transpose(1, 2).reshape(batch, count, channels)
        )
        tokens = tokens + self.projection(context)
        return tokens + self.feedforward(self.feedforward_norm(tokens))


class SpatialGlobalContext(nn.Module):
    """Retain one output token per input location with explicit position ablation."""

    def __init__(self, channels, spatial_size, *, layers, position="none", heads=4):
        super().__init__()

        if (
            type(channels) is not int
            or channels < 8
            or type(heads) is not int
            or heads < 1
            or channels % heads
            or type(spatial_size) is not int
            or not 1 <= spatial_size <= 32
            or type(layers) is not int
            or not 1 <= layers <= 6
            or position not in {"none", "xy"}
        ):
            raise ValueError("Invalid spatial attention configuration")

        self.channels = channels
        self.spatial_size = spatial_size
        self.blocks = nn.ModuleList(
            SpatialAttentionBlock(channels, heads=heads) for _ in range(layers)
        )
        self.position = (
            nn.Sequential(
                nn.Linear(2, channels), nn.GELU(), nn.Linear(channels, channels)
            )
            if position == "xy"
            else None
        )
        row, column = torch.meshgrid(
            torch.linspace(-1, 1, spatial_size),
            torch.linspace(-1, 1, spatial_size),
            indexing="ij",
        )
        self.register_buffer(
            "coordinates",
            torch.stack((column, row), dim=-1).reshape(1, -1, 2),
            persistent=False,
        )

    def forward(self, features):
        if not torch.jit.is_tracing() and tuple(features.shape[1:]) != (
            self.channels,
            self.spatial_size,
            self.spatial_size,
        ):
            raise ValueError("Global context requires its configured spatial frame")

        batch, channels, height, width = features.shape
        tokens = features.flatten(2).transpose(1, 2)
        position = None if self.position is None else self.position(self.coordinates)

        for block in self.blocks:
            tokens = block(tokens, position)

        return tokens.transpose(1, 2).reshape(batch, channels, height, width)

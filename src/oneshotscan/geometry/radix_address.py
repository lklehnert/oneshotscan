"""Image-conditioned categorical programs for complete source addresses."""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class AddressConfig:
    input_edge: int = 640
    grid_hw: tuple[int, int] = (89, 61)
    channels: int = 96
    levels: int = 12
    beam_width: int = 4
    mode: str = "radix"
    lower: float = -0.125
    upper: float = 1.125

    def __post_init__(self):
        if (
            self.input_edge < 64
            or self.input_edge % 32
            or min(self.grid_hw) < 2
            or self.channels < 16
            or self.channels % 16
            or not 1 <= self.levels <= 16
            or not 1 <= self.beam_width <= 16
            or self.mode not in {"radix", "coordinate"}
            or not self.lower < self.upper
        ):
            raise ValueError("Invalid source-address model configuration")


def encode_digits(unit_xy, levels, *, lower=-0.125, upper=1.125):
    if unit_xy.shape[-1] != 2 or not 1 <= levels <= 16:
        raise ValueError("Source addresses require XY pairs and 1..16 levels")

    normalized = (unit_xy - lower) / (upper - lower)

    if (
        not torch.isfinite(normalized).all()
        or ((normalized < 0) | (normalized > 1)).any()
    ):
        raise ValueError("A source address leaves its declared coding range")

    integers = torch.floor(normalized * (1 << levels)).long()
    integers = integers.clamp(0, (1 << levels) - 1)
    digits = []

    for level in range(levels):
        shift = levels - level - 1
        bits = (integers >> shift) & 1
        digits.append(bits[..., 0] + 2 * bits[..., 1])

    return torch.stack(digits, dim=1)


def decode_digits(digits, *, lower=-0.125, upper=1.125):
    if digits.ndim < 2 or not 1 <= digits.shape[1] <= 16:
        raise ValueError("Address digits require a level dimension")

    if (
        not torch.isfinite(digits).all()
        or ((digits < 0) | (digits > 3)).any()
        or (digits != digits.long()).any()
    ):
        raise ValueError("Each quadtree decision must be an integer in 0..3")

    prefix = torch.zeros(
        (*digits.shape[:1], *digits.shape[2:], 2),
        device=digits.device,
        dtype=torch.long,
    )

    for level in range(digits.shape[1]):
        digit = digits[:, level].long()
        bits = torch.stack((digit & 1, digit >> 1), dim=-1)
        prefix = prefix * 2 + bits

    normalized = (prefix.to(torch.float32) + 0.5) / (1 << digits.shape[1])
    return normalized * (upper - lower) + lower


def interpolation_matrix(source_count, target_count):
    positions = torch.linspace(0, source_count - 1, target_count)
    left = positions.floor().long()
    right = (left + 1).clamp(max=source_count - 1)
    fraction = positions - left
    matrix = torch.zeros(target_count, source_count)
    rows = torch.arange(target_count)
    matrix.index_put_((rows, left), 1 - fraction, accumulate=True)
    matrix.index_put_((rows, right), fraction, accumulate=True)
    return matrix


class ResidualChannels(nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1),
        )

    def forward(self, values):
        return values + self.layers(values)


class SourceAddressModel(nn.Module):
    def __init__(self, config=AddressConfig()):
        super().__init__()
        self.config = config
        channels = config.channels
        self.encoder = nn.Sequential(
            nn.Conv2d(3, channels // 2, 5, stride=2, padding=2),
            nn.GroupNorm(8, channels // 2),
            nn.GELU(),
            nn.Conv2d(channels // 2, channels, 3, stride=2, padding=1),
            ResidualChannels(channels),
            nn.Conv2d(channels, channels, 3, stride=2, padding=1),
            ResidualChannels(channels),
            nn.Conv2d(channels, channels, 3, stride=2, padding=1),
            ResidualChannels(channels, 2),
            ResidualChannels(channels, 4),
        )
        self.global_context = nn.Sequential(
            nn.Linear(channels, channels), nn.GELU(), nn.Linear(channels, channels)
        )
        self.context = nn.Sequential(
            nn.Conv2d(channels * 2 + 5, channels * 2, 1),
            nn.GELU(),
            nn.Conv2d(channels * 2, channels, 1),
        )
        self.aspect = nn.Linear(channels, 1)
        self.register_buffer(
            "vertical", interpolation_matrix(config.input_edge // 16, config.grid_hw[0])
        )
        self.register_buffer(
            "horizontal",
            interpolation_matrix(config.input_edge // 16, config.grid_hw[1]),
        )
        y, x = torch.meshgrid(
            torch.linspace(0, 1, config.grid_hw[0]),
            torch.linspace(0, 1, config.grid_hw[1]),
            indexing="ij",
        )
        self.register_buffer(
            "paper_positions", torch.stack((x, y, x * y, x * x, y * y))
        )

        if config.mode == "radix":
            self.level_embedding = nn.Embedding(config.levels, 16)
            self.decisions = nn.Sequential(
                nn.Conv2d(channels + 3 + 16, channels, 1),
                nn.GELU(),
                nn.Conv2d(channels, channels, 1),
                nn.GELU(),
                nn.Conv2d(channels, 4, 1),
            )
        else:
            self.coordinates = nn.Sequential(
                nn.Conv2d(channels, channels, 1),
                nn.GELU(),
                nn.Conv2d(channels, 2, 1),
            )

    def image_context(self, image):
        if image.ndim != 4 or image.shape[1:] != (
            3,
            self.config.input_edge,
            self.config.input_edge,
        ):
            raise ValueError("An address model requires its configured RGB frame")

        encoded = self.encoder(image)
        pooled = encoded.mean(dim=(-2, -1))
        feature = torch.einsum(
            "oh,bchw,pw->bcop", self.vertical, encoded, self.horizontal
        )
        global_feature = self.global_context(pooled)[:, :, None, None].expand_as(
            feature
        )
        positions = self.paper_positions[None].expand(image.shape[0], -1, -1, -1)
        context = self.context(torch.cat((feature, global_feature, positions), dim=1))
        return context, self.aspect(pooled).squeeze(1)

    def decision_logits(self, context, centers, widths, level):
        levels = torch.full(
            (context.shape[0],), level, dtype=torch.long, device=context.device
        )
        embedding = self.level_embedding(levels)[:, :, None, None]
        embedding = embedding.expand(-1, -1, *context.shape[-2:])
        state = torch.cat((centers, widths), dim=1)
        return self.decisions(torch.cat((context, state, embedding), dim=1))

    def teacher_logits(self, image, unit_xy):
        if self.config.mode != "radix":
            raise ValueError("Teacher digit likelihoods require a categorical model")

        digits = encode_digits(
            unit_xy,
            self.config.levels,
            lower=self.config.lower,
            upper=self.config.upper,
        )
        context, aspect = self.image_context(image)
        prefix = torch.zeros_like(unit_xy).permute(0, 3, 1, 2)
        logits = []

        for level in range(self.config.levels):
            width = 1.0 / (1 << level)
            centers = (prefix + 0.5) * width
            widths = torch.full_like(prefix[:, :1], width)
            logits.append(self.decision_logits(context, centers, widths, level))
            digit = digits[:, level]
            bits = torch.stack((digit & 1, digit >> 1), dim=1)
            prefix = prefix * 2 + bits

        return torch.stack(logits, dim=1), aspect

    def decode_context(self, context):
        batch, channels, height, width = context.shape
        prefix = torch.zeros(batch, 1, 2, height, width, device=context.device)
        scores = torch.zeros(batch, 1, height, width, device=context.device)

        for level in range(self.config.levels):
            beams = prefix.shape[1]
            expanded = context[:, None].expand(-1, beams, -1, -1, -1)
            centers = (prefix + 0.5) / (1 << level)
            widths = torch.full_like(centers[:, :, :1], 1.0 / (1 << level))
            logits = self.decision_logits(
                expanded.reshape(batch * beams, channels, height, width),
                centers.reshape(batch * beams, 2, height, width),
                widths.reshape(batch * beams, 1, height, width),
                level,
            ).reshape(batch, beams, 4, height, width)
            candidates = scores[:, :, None] + logits.log_softmax(dim=2)
            candidates = candidates.reshape(batch, beams * 4, height, width)
            count = min(self.config.beam_width, beams * 4)
            scores, indices = candidates.topk(count, dim=1)
            parent = (indices // 4)[:, :, None].expand(-1, -1, 2, -1, -1)
            prefix = prefix.gather(1, parent)
            digit = indices % 4
            bits = torch.stack((digit & 1, digit >> 1), dim=2)
            prefix = prefix * 2 + bits

        normalized = (prefix[:, 0].permute(0, 2, 3, 1) + 0.5) / (
            1 << self.config.levels
        )
        return normalized * (self.config.upper - self.config.lower) + self.config.lower

    def forward(self, image):
        context, aspect = self.image_context(image)

        if self.config.mode == "radix":
            addresses = self.decode_context(context)
        else:
            normalized = self.coordinates(context).sigmoid().permute(0, 2, 3, 1)
            addresses = (
                normalized * (self.config.upper - self.config.lower) + self.config.lower
            )

        return addresses, aspect


def address_loss(model, image, unit_xy, log_aspect):
    if model.config.mode == "radix":
        logits, predicted_aspect = model.teacher_logits(image, unit_xy)
        digits = encode_digits(
            unit_xy,
            model.config.levels,
            lower=model.config.lower,
            upper=model.config.upper,
        )
        targets = F.one_hot(digits, num_classes=4).permute(0, 1, 4, 2, 3)
        geometry = -(logits.log_softmax(dim=2) * targets).sum(dim=2).mean()
    else:
        predicted, predicted_aspect = model(image)
        distance = torch.linalg.vector_norm(predicted - unit_xy, dim=-1)
        geometry = distance.mean() * model.config.input_edge

    aspect = (predicted_aspect - log_aspect).abs().mean()
    total = geometry + aspect
    return total, {"geometry": geometry, "absolute_log_aspect": aspect}


def save_address_model(model, path):
    torch.save(
        {
            "schema": "oneshotscan-radix-source-address-v1",
            "configuration": asdict(model.config),
            "state_dict": model.state_dict(),
        },
        Path(path),
    )


def load_address_model(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)

    if payload.get("schema") != "oneshotscan-radix-source-address-v1":
        raise ValueError("Unsupported categorical source-address model")

    configuration = dict(payload["configuration"])
    configuration["grid_hw"] = tuple(configuration["grid_hw"])
    model = SourceAddressModel(AddressConfig(**configuration))
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device).eval()

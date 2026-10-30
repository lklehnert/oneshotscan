"""RGB-to-paper assignment with a globally balanced transport plan."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class PaperTransportConfig:
    input_size: int = 256
    paper_rows: int = 17
    paper_cols: int = 13
    channels: int = 32
    sinkhorn_iterations: int = 24

    def __post_init__(self):
        if (
            type(self.input_size) is not int
            or not 64 <= self.input_size <= 1024
            or self.input_size % 32
        ):
            raise ValueError("Transport inputs require a multiple of 32 in [64, 1024]")

        if any(
            type(value) is not int or not 3 <= value <= 65 for value in self.paper_hw
        ):
            raise ValueError("Paper assignment requires three to 65 nodes per axis")

        if type(self.channels) is not int or self.channels < 8 or self.channels % 8:
            raise ValueError("Transport channels must be a positive multiple of eight")

        if (
            type(self.sinkhorn_iterations) is not int
            or not 1 <= self.sinkhorn_iterations <= 256
        ):
            raise ValueError("Sinkhorn iteration count must lie in [1, 256]")

    @property
    def paper_hw(self):
        return self.paper_rows, self.paper_cols

    @property
    def source_hw(self):
        side = self.input_size // 8
        return side, side


def node_coordinates(height, width, *, device=None, dtype=torch.float32):
    if min(height, width) < 2:
        raise ValueError("A coordinate lattice requires at least two nodes per axis")

    row, column = torch.meshgrid(
        torch.linspace(-1, 1, height, device=device, dtype=dtype),
        torch.linspace(-1, 1, width, device=device, dtype=dtype),
        indexing="ij",
    )
    return torch.stack((column, row), dim=0)[None]


def paper_quadrature(paper_hw, *, device=None, dtype=torch.float32):
    if len(paper_hw) != 2 or min(paper_hw) < 2:
        raise ValueError("Paper quadrature requires a rectangular lattice")

    row = torch.ones(paper_hw[0], device=device, dtype=dtype)
    column = torch.ones(paper_hw[1], device=device, dtype=dtype)
    row[[0, -1]] = 0.5
    column[[0, -1]] = 0.5
    weights = (row[:, None] * column[None]).flatten()
    return weights / weights.sum()


def bilinear_assignment(xy, source_hw):
    """Splat each supervised paper node into its four surrounding source nodes."""
    if xy.ndim != 4 or xy.shape[1] != 2 or min(xy.shape[-2:]) < 2:
        raise ValueError("Paper coordinates must have shape B x 2 x H x W")

    if len(source_hw) != 2 or min(source_hw) < 2:
        raise ValueError("Source assignment requires a rectangular lattice")

    if not torch.isfinite(xy).all() or (xy.abs() > 1.00001).any():
        raise ValueError("Training coordinates must have finite source-frame support")

    batch, _, rows, columns = xy.shape
    height, width = source_hw
    scale = xy.new_tensor([width - 1, height - 1])[None, :, None]
    points = (xy.flatten(2).clamp(-1, 1) + 1) * 0.5 * scale
    lower = points.floor().long()
    fraction = points - lower
    paper = paper_quadrature((rows, columns), device=xy.device, dtype=xy.dtype)
    plan = xy.new_zeros(batch, rows * columns, height * width)

    for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
        x = (lower[:, 0] + dx).clamp_max(width - 1)
        y = (lower[:, 1] + dy).clamp_max(height - 1)
        weight_x = fraction[:, 0] if dx else 1 - fraction[:, 0]
        weight_y = fraction[:, 1] if dy else 1 - fraction[:, 1]
        weight = paper[None] * weight_x * weight_y
        plan.scatter_add_(2, (y * width + x)[..., None], weight[..., None])

    return plan


def balanced_log_plan(scores, log_paper, log_source, *, iterations=24):
    """Balance finite log-costs against positive, normalized area marginals."""
    if (
        scores.ndim != 3
        or log_paper.shape != scores.shape[:2]
        or log_source.shape != (scores.shape[0], scores.shape[2])
        or type(iterations) is not int
        or iterations < 1
    ):
        raise ValueError("Transport costs, marginals and iteration count disagree")

    if not all(
        torch.isfinite(value).all() for value in (scores, log_paper, log_source)
    ):
        raise ValueError("Log-domain transport requires finite inputs")

    if any(
        value.logsumexp(dim=-1).abs().max() > 1e-4 for value in (log_paper, log_source)
    ):
        raise ValueError("Transport area marginals must sum to one")

    source_scale = torch.zeros_like(log_source)

    for _ in range(iterations):
        paper_scale = log_paper - torch.logsumexp(
            scores + source_scale[:, None], dim=-1
        )
        source_scale = log_source - torch.logsumexp(
            scores + paper_scale[..., None], dim=-2
        )

    return scores + paper_scale[..., None] + source_scale[:, None]


def expected_source_xy(log_plan, paper_hw, source_hw):
    if (
        log_plan.ndim != 3
        or log_plan.shape[1] != math.prod(paper_hw)
        or log_plan.shape[2] != math.prod(source_hw)
    ):
        raise ValueError("Transport decoding requires matching lattice dimensions")

    source = (
        node_coordinates(*source_hw, device=log_plan.device, dtype=log_plan.dtype)
        .flatten(2)[0]
        .T
    )
    conditional = log_plan.softmax(dim=-1)
    xy = (conditional @ source).transpose(1, 2)
    return xy.reshape(log_plan.shape[0], 2, *paper_hw)


def marginal_errors(log_plan, log_paper, log_source):
    plan = log_plan.exp()
    return {
        "paper_max_abs": (plan.sum(dim=-1) - log_paper.exp()).abs().max(),
        "source_max_abs": (plan.sum(dim=-2) - log_source.exp()).abs().max(),
    }


def _block(in_channels, out_channels, *, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            3,
            stride=stride,
            padding=dilation,
            dilation=dilation,
        ),
        nn.GroupNorm(8, out_channels),
        nn.GELU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.GroupNorm(8, out_channels),
        nn.GELU(),
    )


class PaperTransport(nn.Module):
    """Predict unary assignment costs and source-area weights from RGB alone."""

    def __init__(self, config=PaperTransportConfig()):
        super().__init__()
        self.config = config
        channels = config.channels
        self.stem = nn.Sequential(
            _block(5, channels, stride=2),
            _block(channels, 2 * channels, stride=2),
            _block(2 * channels, 3 * channels, stride=2),
        )
        self.context = nn.Sequential(
            _block(3 * channels, 4 * channels, stride=2),
            _block(4 * channels, 4 * channels, stride=2),
            _block(4 * channels, 4 * channels, dilation=2),
        )
        self.source_features = _block(7 * channels + 2, 4 * channels)
        self.cost_head = nn.Conv2d(4 * channels, math.prod(config.paper_hw), 1)
        self.area_head = nn.Conv2d(4 * channels, 1, 1)
        self.aspect_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4 * channels, 1)
        )
        self.register_buffer(
            "image_xy", node_coordinates(config.input_size, config.input_size)
        )
        self.register_buffer("source_xy", node_coordinates(*config.source_hw))
        self.register_buffer("paper_weights", paper_quadrature(config.paper_hw))

    def forward(self, rgb):
        if rgb.ndim != 4 or rgb.shape[1:] != (
            3,
            self.config.input_size,
            self.config.input_size,
        ):
            raise ValueError("Transport inference accepts only configured RGB batches")

        if not torch.isfinite(rgb).all() or (rgb < 0).any() or (rgb > 1).any():
            raise ValueError("RGB inference values must lie in [0, 1]")

        batch = rgb.shape[0]
        local = self.stem(torch.cat((rgb, self.image_xy.expand(batch, -1, -1, -1)), 1))
        context = self.context(local)
        features = self.source_features(
            torch.cat(
                (
                    local,
                    F.interpolate(
                        context,
                        size=self.config.source_hw,
                        mode="bilinear",
                        align_corners=True,
                    ),
                    self.source_xy.expand(batch, -1, -1, -1),
                ),
                dim=1,
            )
        )
        scores = self.cost_head(features).flatten(2)
        log_source = self.area_head(features).flatten(1).log_softmax(dim=-1)
        log_paper = self.paper_weights.log()[None].expand(batch, -1)
        log_plan = balanced_log_plan(
            scores,
            log_paper,
            log_source,
            iterations=self.config.sinkhorn_iterations,
        )
        return {
            "log_plan": log_plan,
            "log_source": log_source,
            "log_paper": log_paper,
            "xy": expected_source_xy(
                log_plan, self.config.paper_hw, self.config.source_hw
            ),
            "log_aspect": self.aspect_head(context).flatten(),
        }


def assignment_loss(prediction, target_xy, target_log_aspect, source_hw):
    target = bilinear_assignment(target_xy, source_hw)

    if prediction["log_plan"].shape != target.shape:
        raise ValueError(
            "The assignment target and prediction must have matching nodes"
        )

    if prediction["log_aspect"].shape != target_log_aspect.shape:
        raise ValueError("Aspect targets must match the RGB batch")

    target_source = target.sum(dim=-2)
    target_log = target.clamp_min(1e-12).log()
    plan_kl = (target * (target_log - prediction["log_plan"])).sum((1, 2)).mean()
    mass_kl = (
        (
            target_source
            * (target_source.clamp_min(1e-12).log() - prediction["log_source"])
        )
        .sum(-1)
        .mean()
    )
    aspect = F.smooth_l1_loss(prediction["log_aspect"], target_log_aspect)
    total = plan_kl + mass_kl + 0.1 * aspect
    return total, {"plan_kl": plan_kl, "source_mass_kl": mass_kl, "aspect": aspect}

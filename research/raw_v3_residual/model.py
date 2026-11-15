"""Small bounded coordinate corrector driven by original-RGB anchor analysis."""

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.boundary_refinement import cell_jacobians
from oneshotscan.pipeline.raw_scan import check_grid, render_raw


@dataclass(frozen=True)
class ResidualConfig:
    analysis_hw: tuple[int, int] = (356, 244)
    grid_hw: tuple[int, int] = (89, 61)
    normalized_limit: float = 0.08
    minimum_jacobian_ratio: float = 0.25

    def to_dict(self):
        # JSON and weights-only checkpoint containers must compare identically.
        return {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in asdict(self).items()
        }


def resize_map(xy, size):
    return F.interpolate(xy, size=size, mode="bilinear", align_corners=True)


def material_chart(batch, size, *, device, dtype):
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, size[0], device=device, dtype=dtype),
        torch.linspace(-1, 1, size[1], device=device, dtype=dtype),
        indexing="ij",
    )
    return torch.stack((x, y))[None].expand(batch, -1, -1, -1)


def rectified_inputs(original_rgb, anchor, size):
    """Analyze original RGB; explicitly distinguish padding from observed pixels."""
    if (
        original_rgb.ndim != 4
        or original_rgb.shape[1] != 3
        or anchor.ndim != 4
        or anchor.shape[1] != 2
        or len(original_rgb) != len(anchor)
    ):
        raise ValueError("Expected batched RGB and normalized endpoint xy")

    if not torch.isfinite(original_rgb).all() or not torch.isfinite(anchor).all():
        raise ValueError("Nonfinite RGB or anchor")

    source = resize_map(anchor, size)
    support = ((source >= -1) & (source <= 1)).all(dim=1, keepdim=True)

    rgb = F.grid_sample(
        original_rgb,
        source.permute(0, 2, 3, 1),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    chart = material_chart(len(anchor), size, device=anchor.device, dtype=anchor.dtype)
    return torch.cat((rgb, source, support.to(rgb.dtype), chart), dim=1)


def _block(inputs, outputs, *, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(
            inputs, outputs, 3, stride=stride, padding=dilation, dilation=dilation
        ),
        nn.GroupNorm(4, outputs),
        nn.SiLU(),
    )


class NativeResidual(nn.Module):
    def __init__(self, config=ResidualConfig()):
        super().__init__()
        self.config = config

        self.encoder = nn.Sequential(_block(8, 24, stride=2), _block(24, 48, stride=2))
        self.local = nn.Sequential(*[_block(48, 48, dilation=d) for d in (1, 2, 4)])
        self.context = nn.Sequential(
            nn.AvgPool2d(2, ceil_mode=True), _block(48, 48), _block(48, 48)
        )
        self.fuse = _block(96, 48)
        self.head = nn.Conv2d(48, 2, 3, padding=1)

        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, original_rgb, anchor):
        high_anchor = resize_map(anchor, self.config.grid_hw)
        features = self.encoder(
            rectified_inputs(original_rgb, anchor, self.config.analysis_hw)
        )
        local = self.local(features)
        context = resize_map(self.context(features), local.shape[-2:])
        correction = self.head(self.fuse(torch.cat((local, context), dim=1)))
        correction = resize_map(correction, self.config.grid_hw).tanh()
        return high_anchor + self.config.normalized_limit * correction


def pixel_maps(normalized, source_hw):
    """CHW tensor/array to HWC integer-centered source pixels, no gauge change."""
    array = (
        normalized.detach().cpu().numpy()
        if torch.is_tensor(normalized)
        else np.asarray(normalized)
    )
    return (
        (array.transpose(1, 2, 0).astype(np.float64) + 1)
        * np.array([source_hw[1] - 1, source_hw[0] - 1])
        / 2
    )


def supported_nodes(xy, source_hw):
    return (
        np.isfinite(xy).all(axis=-1)
        & (xy >= 0).all(axis=-1)
        & (xy <= [source_hw[1] - 1, source_hw[0] - 1]).all(axis=-1)
    )


def guard_proposal(anchor, proposal, source_hw, config=ResidualConfig()):
    """Reference-free exact fallback; never repair an invalid anchor with labels."""
    anchor = np.asarray(anchor, dtype=np.float64)
    proposal = np.asarray(proposal, dtype=np.float64)
    check_grid(anchor)
    reason = None

    if proposal.shape != anchor.shape or not np.isfinite(proposal).all():
        reason = "nonfinite-or-shape"
    else:
        determinants = cell_jacobians(proposal)
        ratios = determinants / cell_jacobians(anchor)
        limit = (
            config.normalized_limit * np.array([source_hw[1] - 1, source_hw[0] - 1]) / 2
        )
        if np.any(determinants <= 1e-8) or np.any(
            ratios < config.minimum_jacobian_ratio
        ):
            reason = "jacobian"
        elif np.any(np.abs(proposal - anchor) > limit + 1e-4):
            reason = "trust-region"
        elif np.any(
            supported_nodes(anchor, source_hw) & ~supported_nodes(proposal, source_hw)
        ):
            reason = "support-loss"
    return (anchor.copy() if reason else proposal.copy()), reason


def predict_original(model, original_rgb, anchor_xy):
    """Prediction adapter for arbitrary original RGB, returning geometry only."""
    photo = np.asarray(original_rgb)
    if photo.dtype != np.uint8 or photo.ndim != 3 or photo.shape[-1] != 3:
        raise ValueError("Expected original uint8 RGB, after EXIF orientation")

    source_hw = photo.shape[:2]
    check_grid(anchor_xy)
    normalized = 2 * np.asarray(anchor_xy) / [source_hw[1] - 1, source_hw[0] - 1] - 1
    device = next(model.parameters()).device
    anchor = torch.as_tensor(
        normalized.transpose(2, 0, 1), dtype=torch.float32, device=device
    )[None]
    rgb = (
        torch.as_tensor(photo.transpose(2, 0, 1).copy(), device=device).float()[None]
        / 255
    )

    with torch.inference_mode():
        proposal = pixel_maps(model(rgb, anchor)[0], source_hw)
        high_anchor = pixel_maps(resize_map(anchor, model.config.grid_hw)[0], source_hw)

    accepted, reason = guard_proposal(high_anchor, proposal, source_hw, model.config)
    return accepted, {
        "fallback_reason": reason,
        "grid_alignment": "endpoints",
        "source_hw": list(source_hw),
        "raw_proposal_xy": proposal,
    }


def render_original(original_rgb, accepted_xy, output_hw):
    """Final texture samples original RGB, never the network's analysis image."""
    return render_raw(original_rgb, accepted_xy, output_hw)

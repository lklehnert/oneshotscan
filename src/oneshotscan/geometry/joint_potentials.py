"""RGB-conditioned categorical source sites and joint neighbor potentials."""

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.joint_discrete_map import grid_edges, joint_grid_map


@dataclass(frozen=True)
class JointPotentialConfig:
    grid_hw: tuple = (33, 25)
    image_edge: int = 128
    bins: int = 16
    candidates: int = 4
    channels: int = 32
    hidden: int = 256
    lower: float = -0.125
    upper: float = 1.125
    analysis_edge: int = 640
    pair_sigma_analysis_px: float = 2.0

    def validate(self):
        if min(self.grid_hw) < 2 or self.image_edge < 32 or self.image_edge % 8:
            raise ValueError(
                "The material grid and RGB overview dimensions are invalid"
            )

        if self.bins < 2 or not 1 <= self.candidates <= self.bins**2:
            raise ValueError("Candidate counts must fit the source-cell vocabulary")

        if min(self.channels, self.hidden) < 8 or self.analysis_edge < 32:
            raise ValueError("Feature dimensions and analysis size are too small")

        if not np.isfinite([self.lower, self.upper, self.pair_sigma_analysis_px]).all():
            raise ValueError("Source-domain settings must be finite")

        if self.lower >= self.upper or self.pair_sigma_analysis_px <= 0:
            raise ValueError("The source domain and pair scale must be positive")

    def to_dict(self):
        return asdict(self)


class JointPotentialModel(nn.Module):
    """Fresh spatial RGB features; no prior mapper or coordinate expectation."""

    def __init__(self, config=JointPotentialConfig()):
        super().__init__()
        config.validate()
        self.config = config
        nodes = int(np.prod(config.grid_hw))
        feature_edge = config.image_edge // 8
        channels = config.channels
        self.photo_encoder = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(16, channels, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(feature_edge**2 * channels, config.hidden),
            nn.GELU(),
        )
        self.material_features = nn.Linear(config.hidden, nodes * channels)
        self.unary_head = nn.Linear(channels, config.bins**2)
        self.subcell_head = nn.Linear(channels, 2 * config.bins**2)
        self.pair_head = nn.Sequential(
            nn.Linear(2 * channels, channels), nn.GELU(), nn.Linear(channels, 2)
        )
        self.aspect_head = nn.Linear(config.hidden, 1)
        self.register_buffer("edges", torch.from_numpy(grid_edges(config.grid_hw)))

    def forward(self, image):
        edge = self.config.image_edge

        if image.ndim != 4 or image.shape[1:] != (3, edge, edge):
            raise ValueError(
                "The joint potential model needs its declared RGB overview"
            )

        global_features = self.photo_encoder(image)
        features = F.gelu(self.material_features(global_features)).reshape(
            image.shape[0], -1, self.config.channels
        )
        logits = self.unary_head(features)
        subcells = self.subcell_head(features).reshape(
            image.shape[0], -1, self.config.bins**2, 2
        )
        subcells = 0.5 * torch.tanh(subcells)
        pairs = torch.cat(
            (features[:, self.edges[:, 0]], features[:, self.edges[:, 1]]), dim=-1
        )
        displacements = self.pair_head(pairs)
        log_aspect = self.aspect_head(global_features).squeeze(-1)
        return logits, subcells, displacements, log_aspect


def quantize_targets(target, config):
    """Training targets use source-axis units; inference never calls this function."""
    config.validate()

    if target.shape[-1] != 2 or not torch.isfinite(target).all():
        raise ValueError("Training source coordinates must be finite XY points")

    if (target < config.lower).any() or (target > config.upper).any():
        raise ValueError("Training targets fall outside the declared source vocabulary")

    scaled = (target - config.lower) * config.bins / (config.upper - config.lower)
    indices = scaled.floor().long().clamp(0, config.bins - 1)
    labels = indices[..., 1] * config.bins + indices[..., 0]
    subcells = scaled - indices - 0.5
    return labels, subcells


def decode_cells(labels, subcells, config):
    indices = torch.stack((labels % config.bins, labels // config.bins), dim=-1)
    fraction = (indices.to(subcells.dtype) + 0.5 + subcells) / config.bins
    return config.lower + (config.upper - config.lower) * fraction


def training_objective(prediction, targets, log_aspects, config):
    logits, subcells, displacements, predicted_aspects = prediction
    labels, expected_subcells = quantize_targets(targets, config)
    selected_subcells = subcells.gather(
        2, labels[..., None, None].expand(-1, -1, 1, 2)
    ).squeeze(2)
    unit = (config.upper - config.lower) * (config.analysis_edge - 1) / config.bins
    classification = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
    subcell_error = F.smooth_l1_loss(selected_subcells * unit, expected_subcells * unit)
    edges = torch.as_tensor(grid_edges(config.grid_hw), device=targets.device)
    expected_displacement = targets[:, edges[:, 1]] - targets[:, edges[:, 0]]
    pair_error = F.smooth_l1_loss(
        displacements * (config.analysis_edge - 1),
        expected_displacement * (config.analysis_edge - 1),
    )
    aspect_error = F.l1_loss(predicted_aspects, log_aspects)
    total = classification + 0.1 * subcell_error + 0.1 * pair_error + aspect_error
    return total, {
        "categorical_nll": classification,
        "subcell_huber_analysis_px": subcell_error,
        "pair_displacement_huber_analysis_px": pair_error,
        "absolute_log_aspect": aspect_error,
    }


def retained_candidates(prediction, config):
    logits, subcells, displacements, log_aspects = prediction
    indices = logits.topk(config.candidates, dim=-1).indices
    offsets = subcells.gather(2, indices[..., None].expand(-1, -1, -1, 2))
    candidates = decode_cells(indices, offsets, config)
    unary = -logits.log_softmax(dim=-1).gather(2, indices)
    return candidates, unary, displacements, log_aspects


@torch.no_grad()
def decode_joint(prediction, config, *, iterations=30):
    """Return hard source positions and a bound only for the retained candidates."""
    candidates, unary, displacements, log_aspects = retained_candidates(
        prediction, config
    )
    points = candidates.detach().cpu().double().numpy()
    costs = unary.detach().cpu().double().numpy()
    deltas = displacements.detach().cpu().double().numpy()
    edges = grid_edges(config.grid_hw)
    sigma = config.pair_sigma_analysis_px / (config.analysis_edge - 1)
    maps, diagnostics = [], []

    for sites, node_costs, expected in zip(points, costs, deltas):
        difference = sites[edges[:, 1], None, :, :] - sites[edges[:, 0], :, None, :]
        pairwise = np.sum((difference - expected[:, None, None, :]) ** 2, axis=-1)
        pairwise /= 2 * sigma**2
        selected = joint_grid_map(
            node_costs, pairwise, config.grid_hw, iterations=iterations
        )
        maps.append(sites[np.arange(len(sites)), selected.labels])
        diagnostics.append(
            {
                "energy": selected.energy,
                "lower_bound": selected.lower_bound,
                "gap": selected.gap,
                "iterations": selected.iterations,
                "optimal_for_retained_candidates": selected.optimal_for_supplied_costs,
                "independent_energy": selected.independent_energy,
                "selected_non_top_unary_fraction": float(np.mean(selected.labels != 0)),
            }
        )

    return np.asarray(maps), log_aspects.detach().cpu().numpy(), diagnostics

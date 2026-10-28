"""Joint source-aligned UV prediction and differentiable backward-map inversion."""

import torch
from torch import nn

from oneshotscan.geometry.dense_map import DenseBackwardUNet
from oneshotscan.geometry.latent_query import sample_latent_field


def sample_coordinates(field, coordinates):
    """Evaluate a BCHW field at a B2HW coordinate array inside the unit image."""
    queries = coordinates.flatten(2).transpose(1, 2).clamp(0, 1)
    samples = sample_latent_field(field, queries)
    return samples.transpose(1, 2).reshape(
        coordinates.shape[0], field.shape[1], *coordinates.shape[-2:]
    )


def forward_jacobian(field, coordinates):
    """Estimate each source-coordinate derivative with one-sided edge support."""
    columns = []

    for axis, size in enumerate((field.shape[-1], field.shape[-2])):
        offset = coordinates.new_zeros(1, 2, 1, 1)
        offset[:, axis] = 1 / (size - 1)
        lower = (coordinates - offset).clamp(0, 1)
        upper = (coordinates + offset).clamp(0, 1)
        separation = upper[:, axis : axis + 1] - lower[:, axis : axis + 1]
        derivative = sample_coordinates(field, upper) - sample_coordinates(field, lower)
        columns.append(derivative / separation.clamp_min(1e-6))

    return columns[0], columns[1]


def refine_inverse(field, initial, material, *, iterations=3, maximum_step=0.1):
    """Invert source UV values with safeguarded, per-point Newton steps.

    A point moves only when its forward residual decreases. This leaves singular
    or reversed neighborhoods unchanged instead of inventing an inverse there.
    The image supplies the field; annotations never enter this solver.
    """
    if type(iterations) is not int or not 1 <= iterations <= 8:
        raise ValueError("Inverse refinement needs one to eight iterations")

    if not 0 < maximum_step <= 0.25:
        raise ValueError("Inverse steps must be positive and bounded")

    coordinates = initial.clamp(0, 1)
    target = material.expand(initial.shape[0], -1, -1, -1)
    stages = []

    for _ in range(iterations):
        residual = sample_coordinates(field, coordinates) - target
        horizontal, vertical = forward_jacobian(field, coordinates)
        determinant = (
            horizontal[:, 0:1] * vertical[:, 1:2]
            - horizontal[:, 1:2] * vertical[:, 0:1]
        )
        invertible = determinant > 1e-4
        denominator = torch.where(invertible, determinant, torch.ones_like(determinant))
        correction = (
            torch.cat(
                (
                    vertical[:, 1:2] * residual[:, 0:1]
                    - vertical[:, 0:1] * residual[:, 1:2],
                    horizontal[:, 0:1] * residual[:, 1:2]
                    - horizontal[:, 1:2] * residual[:, 0:1],
                ),
                dim=1,
            )
            / denominator
        )
        length = torch.linalg.vector_norm(correction, dim=1, keepdim=True)
        correction = correction * (maximum_step / length.clamp_min(maximum_step))
        correction = torch.where(invertible, correction, torch.zeros_like(correction))
        best_coordinates = coordinates
        best_error = residual.square().sum(1, keepdim=True)

        for fraction in (1.0, 0.5, 0.25):
            candidate = (coordinates - fraction * correction).clamp(0, 1)
            candidate_error = (sample_coordinates(field, candidate) - target).square()
            candidate_error = candidate_error.sum(1, keepdim=True)
            improved = candidate_error < best_error
            best_coordinates = torch.where(improved, candidate, best_coordinates)
            best_error = torch.where(improved, candidate_error, best_error)

        coordinates = best_coordinates
        stages.append(coordinates)

    return stages


class JointInverseMap(DenseBackwardUNet):
    """Learn forward and backward coordinate fields with one spatial encoder.

    The full-input-resolution forward head is aligned with photographed content.
    The backward head supplies initial coordinates on the material lattice. Both
    heads and their shared encoder train from scratch with coordinate labels.
    Newton refinement couples the two maps without a global smooth-map fit.
    """

    def __init__(self, config):
        super().__init__(config)
        self.source_uv = nn.Sequential(
            nn.Conv2d(config.base_channels, 8, 3, padding=1),
            nn.PixelShuffle(2),
        )
        nn.init.zeros_(self.source_uv[0].weight)
        nn.init.zeros_(self.source_uv[0].bias)
        self.register_buffer(
            "source_coordinates", (self.input_coordinates + 1) / 2, persistent=False
        )

    def describe_mapping(self):
        return {
            **super().describe_mapping(),
            "architecture": "joint source-aligned forward and backward coordinate fields",
            "refinement_iterations": 3,
            "forward_field_hw": [self.config.input_size, self.config.input_size],
            "forward_coordinate_supervision": True,
            "differentiable_inverse_refinement": True,
            "global_smooth_fit_in_network": False,
            "frozen_coarse_model_used": False,
            "annotation_inputs_used": False,
        }

    def joint_predictions(self, rgb, mask):
        features = self.spatial_features(rgb, mask)
        locations = self.material.flatten(2).transpose(1, 2)
        raw = sample_latent_field(self.field(features), locations)
        raw = raw.transpose(1, 2).reshape(rgb.shape[0], 5, *self.config.grid_hw)
        initial = self.material + self.config.maximum_displacement * torch.tanh(
            raw[:, :2]
        )
        shape = torch.tanh(raw[:, 2:])
        forward = (
            self.source_coordinates
            + self.config.maximum_displacement * torch.tanh(self.source_uv(features))
        )
        coordinates = [initial]
        coordinates.extend(refine_inverse(forward, initial, self.material))
        stages = [torch.cat((xy, shape), dim=1) for xy in coordinates]
        return stages, forward

    def training_predictions(self, rgb, mask):
        stages, _ = self.joint_predictions(rgb, mask)
        return stages

    def predict_field(self, rgb, mask):
        return self.training_predictions(rgb, mask)[-1]


def joint_forward_loss(forward, stages, batch):
    """Supervise UV with backward-label Jacobians to keep source-pixel units.

    Dense material correspondences give forward samples without a rasterized
    inverse-label cache. The label Jacobian converts paper-UV residuals to the
    existing 320-equivalent source error convention used for training only.
    Native-photo pixels remain the qualification metric in the evaluator.
    """
    from oneshotscan.geometry.map_training import coordinate_targets

    target_xy, _, source_scale = coordinate_targets(batch, stages[-1].shape[-2:])
    height, width = target_xy.shape[-2:]
    rows, columns = torch.meshgrid(
        torch.linspace(0, 1, height, device=forward.device, dtype=forward.dtype),
        torch.linspace(0, 1, width, device=forward.device, dtype=forward.dtype),
        indexing="ij",
    )
    material = torch.stack((columns, rows))[None]
    horizontal, vertical = torch.gradient(
        target_xy,
        spacing=(1 / (width - 1), 1 / (height - 1)),
        dim=(3, 2),
    )
    supported = ((target_xy >= 0) & (target_xy <= 1)).all(1)

    def source_distance(uv_residual):
        source_delta = horizontal * uv_residual[:, :1] + vertical * uv_residual[:, 1:]
        delta = torch.einsum("bij,bjhw->bihw", source_scale, source_delta)
        return (delta.square().sum(1) + 1e-4).sqrt()

    forward_residual = sample_coordinates(forward, target_xy) - material
    distance = source_distance(forward_residual)
    valid_distance = distance[supported]

    if valid_distance.numel() == 0:
        raise ValueError(
            "Joint map supervision has no source-supported correspondences"
        )

    tail_count = max(1, int(valid_distance.numel() * 0.05))
    forward_loss = (
        valid_distance.mean() + 0.25 * valid_distance.topk(tail_count).values.mean()
    )
    cycle_residual = sample_coordinates(forward, stages[-1][:, :2]) - material
    cycle = source_distance(cycle_residual)[supported].mean()
    loss = forward_loss + 0.1 * cycle
    return loss, {"forward_320eq": forward_loss, "cycle_320eq": cycle}

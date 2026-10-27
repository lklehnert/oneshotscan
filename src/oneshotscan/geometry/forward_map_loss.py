"""Image-aligned material-coordinate supervision measured in source displacement."""

import torch
from torch.nn import functional as F

from oneshotscan.geometry.latent_query import sample_latent_field
from oneshotscan.geometry.map_training import (
    cell_jacobians,
    coordinate_targets,
    fold_weights,
)


def source_jacobian(source_xy):
    """Differentiate source coordinates along the closed material UV axes."""
    rows, columns = source_xy.shape[-2:]
    vertical, horizontal = torch.gradient(
        source_xy,
        spacing=(1 / (rows - 1), 1 / (columns - 1)),
        dim=(-2, -1),
        edge_order=1,
    )
    return torch.cat((horizontal, vertical), dim=1)


def project_uv_displacement(delta, jacobian):
    """Use the annotated local source Jacobian only as a training loss metric."""
    return jacobian[:, :2] * delta[:, :1] + jacobian[:, 2:] * delta[:, 1:]


def sample_image_field(field, locations):
    """Return samples and a validity mask without treating clamped edges as labels."""
    inside = ((locations >= 0) & (locations <= 1)).all(dim=1)
    safe_locations = locations.detach().clamp(0, 1).flatten(2).transpose(1, 2)
    sampled = sample_latent_field(field, safe_locations).transpose(1, 2)
    return (
        sampled.reshape(field.shape[0], field.shape[1], *locations.shape[-2:]),
        inside,
    )


def masked_statistics(distance, support, weights):
    """Average per capture so foreground area cannot change a capture's weight."""
    means = []
    tails = []

    for sample_distance, sample_support, sample_weight in zip(
        distance, support, weights
    ):
        values = sample_distance[sample_support]
        weights_inside = sample_weight[sample_support]

        if values.numel() < 16:
            raise ValueError("Dense UV supervision needs at least 16 supported points")

        means.append((values * weights_inside).sum() / weights_inside.sum())
        tail_count = max(1, int(values.numel() * 0.05))
        tails.append(values.topk(tail_count).values.mean())

    return torch.stack(means).mean(), torch.stack(tails).mean()


def forward_mapping_loss(stages, batch, *, topology_weight=0.0):
    """Supervise a dense UV field and its samples at known material locations.

    UV residuals are converted to locally equivalent source displacements for
    optimization. Validation uses the actual inverted source map in native
    pixels; this local training approximation cannot establish qualification.
    Annotation support is separate from the predicted foreground mask.
    """
    if len(stages) != 1:
        raise ValueError("Dense forward supervision expects one image-aligned field")

    field = stages[0]
    target_uv = batch["material_uv"].to(field.dtype)
    support = batch["label_support"][:, 0].bool()

    if (
        field.shape[-2:] != target_uv.shape[-2:]
        or support.shape != target_uv[:, 0].shape
    ):
        raise ValueError(
            "Dense UV fields and supported targets must share image pixels"
        )

    grid_hw = batch["canonical_xy"].shape[1:3]
    target_xy, target_shape, source_scale = coordinate_targets(batch, grid_hw)
    source_xy = torch.einsum("bij,bjhw->bihw", source_scale, target_xy)
    jacobian = source_jacobian(source_xy)
    safe_uv = target_uv.detach().clamp(0, 1).flatten(2).transpose(1, 2)
    sampled_jacobian = sample_latent_field(jacobian, safe_uv).transpose(1, 2)
    sampled_jacobian = sampled_jacobian.reshape(field.shape[0], 4, *field.shape[-2:])
    dense_delta = project_uv_displacement(field[:, :2] - target_uv, sampled_jacobian)
    dense_distance = (dense_delta.square().sum(1) + 1e-4).sqrt()
    weights = fold_weights(target_shape)
    dense_weights = sample_latent_field(weights[:, None], safe_uv)[..., 0]
    dense_weights = dense_weights.reshape_as(support)
    dense_position, dense_tail = masked_statistics(
        dense_distance, support, dense_weights
    )

    sampled_field, inside = sample_image_field(field, target_xy)
    row, column = torch.meshgrid(
        torch.linspace(0, 1, grid_hw[0], device=field.device, dtype=field.dtype),
        torch.linspace(0, 1, grid_hw[1], device=field.device, dtype=field.dtype),
        indexing="ij",
    )
    material = torch.stack((column, row))[None].expand(field.shape[0], -1, -1, -1)
    sampled_support, _ = sample_image_field(
        batch["label_support"].to(field.dtype), target_xy
    )
    lattice_support = inside & (sampled_support[:, 0] >= 1 - 1e-6)
    lattice_delta = project_uv_displacement(sampled_field[:, :2] - material, jacobian)
    lattice_distance = (lattice_delta.square().sum(1) + 1e-4).sqrt()
    lattice_position, lattice_tail = masked_statistics(
        lattice_distance, lattice_support, weights
    )
    position = 0.5 * (dense_position + lattice_position)
    tail = 0.5 * (dense_tail + lattice_tail)

    horizontal = lattice_delta[..., 1:] - lattice_delta[..., :-1]
    vertical = lattice_delta[..., 1:, :] - lattice_delta[..., :-1, :]
    horizontal_support = lattice_support[..., 1:] & lattice_support[..., :-1]
    vertical_support = lattice_support[..., 1:, :] & lattice_support[..., :-1, :]
    increments = (
        horizontal.abs().mean(1)[horizontal_support].mean()
        + vertical.abs().mean(1)[vertical_support].mean()
    )
    shape_error = F.smooth_l1_loss(
        sampled_field[:, 2:], target_shape, beta=0.02, reduction="none"
    ).mean(1)
    shape = shape_error[lattice_support].mean()
    loss = position + 0.25 * tail + 0.5 * increments + 2 * shape
    components = {
        "position_320eq": position,
        "tail_320eq": tail,
        "increments_320eq": increments,
        "relative_shape": shape,
    }

    if topology_weight:
        eligible = F.avg_pool2d(lattice_support[:, None].float(), 2, stride=1) == 1
        normalization = (grid_hw[0] - 1) * (grid_hw[1] - 1)
        determinants = cell_jacobians(sampled_field[:, :2])
        violation = F.relu(0.1 - determinants * normalization)
        selected = violation[eligible.expand_as(violation)]

        if not selected.numel():
            raise ValueError("Dense UV topology supervision needs a supported cell")

        topology = F.smooth_l1_loss(selected, torch.zeros_like(selected), beta=0.1)
        loss = loss + topology_weight * topology
        components["orientation_violation"] = topology

    return loss, components

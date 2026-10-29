"""Compare learned sampling maps using the same data, loss and native validation."""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from oneshotscan.boundary.model import predict_boundary
from oneshotscan.data.foreground import ForegroundPages, collate_foregrounds
from oneshotscan.data.io import write_json
from oneshotscan.data.native_rgb_data import (
    native_rgb_path,
    native_validation_composition,
)
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.data.training_state import (
    BatchOrder,
    next_accepted_batch,
    restore_progress,
    save_progress,
)
from oneshotscan.evaluation.photo_geometry import (
    distribution,
    sample_grid,
    unit_lattice,
)
from oneshotscan.geometry.recurrent import (
    RecurrentBackwardNet,
    RecurrentMapConfig,
    initialize_recurrent,
    save_recurrent_checkpoint,
)
from oneshotscan.geometry.map_inference import predict_backward_map
from oneshotscan.geometry.label_consistency import (
    label_cycle_losses,
    validate_label_weights,
)


def fold_weights(shape):
    """Give normal-direction changes extra weight while retaining every node."""
    horizontal = shape[..., :, 2:] - shape[..., :, :-2]
    vertical = shape[..., 2:, :] - shape[..., :-2, :]
    horizontal = F.pad(horizontal, (1, 1, 0, 0), mode="replicate")
    vertical = F.pad(vertical, (0, 0, 1, 1), mode="replicate")
    normal = F.normalize(torch.cross(horizontal, vertical, dim=1), dim=1, eps=1e-6)
    change_x = (normal[..., 1:] - normal[..., :-1]).square().sum(1).sqrt()
    change_y = (normal[..., 1:, :] - normal[..., :-1, :]).square().sum(1).sqrt()
    change = F.pad(change_x, (0, 1, 0, 0)) + F.pad(change_y, (0, 0, 0, 1))
    change = F.avg_pool2d(change[:, None], 5, stride=1, padding=2)[:, 0]
    return 1 + 4 * (change / 0.35).clamp(0, 1)


def coordinate_targets(batch, grid_hw):
    source = batch["canonical_xy"].permute(0, 3, 1, 2)
    shape = batch["canonical_xyz"].permute(0, 3, 1, 2)
    source = F.interpolate(source, size=grid_hw, mode="bilinear", align_corners=True)
    shape = F.interpolate(shape, size=grid_hw, mode="bilinear", align_corners=True)
    transform = batch["unit_to_photo"]
    source_xy = source.flatten(2)
    homogeneous = torch.cat((source_xy, torch.ones_like(source_xy[:, :1])), dim=1)
    unit = torch.linalg.solve(transform, homogeneous)
    unit = (unit[:, :2] / unit[:, 2:3]).reshape_as(source)
    photo_wh = batch["photo_hw"][:, [1, 0]].to(source.dtype)
    source_scale = transform[:, :2, :2] * (320 / photo_wh)[:, :, None]
    return unit, shape, source_scale


def cell_jacobians(grid):
    """Return the bilinear map's determinant at all four corners of every cell."""
    top = grid[..., :-1, 1:] - grid[..., :-1, :-1]
    bottom = grid[..., 1:, 1:] - grid[..., 1:, :-1]
    left = grid[..., 1:, :-1] - grid[..., :-1, :-1]
    right = grid[..., 1:, 1:] - grid[..., :-1, 1:]
    pairs = ((top, left), (top, right), (bottom, left), (bottom, right))
    return torch.stack(
        [
            horizontal[:, 0] * vertical[:, 1] - horizontal[:, 1] * vertical[:, 0]
            for horizontal, vertical in pairs
        ],
        dim=1,
    )


def orientation_loss(prediction, target):
    """Penalize local reversals while retaining resolved geometric creases.

    A bilinear cell's determinant is affine in its two material coordinates.
    Checking all corners bounds its sign throughout the cell. Two diagonal
    triangle areas alone can miss a concave cell.
    """
    normalization = (prediction.shape[-2] - 1) * (prediction.shape[-1] - 1)
    expected = cell_jacobians(target).detach().clamp_min(0)
    actual = cell_jacobians(prediction)
    violation = F.relu((0.1 * expected - actual) * normalization)
    return F.smooth_l1_loss(violation, torch.zeros_like(violation), beta=0.1)


def surface_normal_loss(prediction, target):
    """Match local directions where annotation surface tangents are valid."""

    def normals(surface):
        horizontal = surface[..., :-1, 1:] - surface[..., :-1, :-1]
        vertical = surface[..., 1:, :-1] - surface[..., :-1, :-1]
        cross = torch.cross(horizontal, vertical, dim=1)
        magnitude = torch.linalg.vector_norm(cross, dim=1)
        return F.normalize(cross, dim=1, eps=1e-8), magnitude

    expected, magnitude = normals(target)
    actual, _ = normals(prediction)
    valid = magnitude > 1e-8
    distance = (1 - (actual * expected).sum(1)).clamp(0, 2)
    return (distance * valid).sum() / valid.sum().clamp_min(1)


def validate_surface_weights(shape_weight, normal_weight):
    if any(
        type(value) not in (int, float)
        or not np.isfinite(value)
        or not 0 <= value <= 1000
        for value in (shape_weight, normal_weight)
    ):
        raise ValueError("Surface loss weights must be finite and nonnegative")


def mapping_loss(
    stages,
    batch,
    *,
    topology_weight=0.0,
    shape_weight=2.0,
    normal_weight=0.0,
    line_weight=0.0,
    cycle_weight=0.0,
):
    validate_surface_weights(shape_weight, normal_weight)
    validate_label_weights(line_weight, cycle_weight)

    target_xy, target_shape, source_scale = coordinate_targets(
        batch, stages[-1].shape[-2:]
    )
    weights = fold_weights(target_shape)
    position_losses = []
    tail_losses = []
    increment_losses = []
    stage_weights = []

    for index, prediction in enumerate(stages):
        delta = torch.einsum(
            "bij,bjhw->bihw", source_scale, prediction[:, :2] - target_xy
        )
        distance = (delta.square().sum(1) + 1e-4).sqrt()
        position_losses.append((distance * weights).sum() / weights.sum())
        tail_count = max(1, int(distance.shape[-2] * distance.shape[-1] * 0.05))
        tail_losses.append(distance.flatten(1).topk(tail_count, dim=1).values.mean())
        horizontal = delta[..., 1:] - delta[..., :-1]
        vertical = delta[..., 1:, :] - delta[..., :-1, :]
        increment_losses.append(horizontal.abs().mean() + vertical.abs().mean())
        stage_weights.append(0.8 ** (len(stages) - index - 1))

    normalizer = sum(stage_weights)
    position = (
        sum(w * loss for w, loss in zip(stage_weights, position_losses)) / normalizer
    )
    tail = sum(w * loss for w, loss in zip(stage_weights, tail_losses)) / normalizer
    increments = (
        sum(w * loss for w, loss in zip(stage_weights, increment_losses)) / normalizer
    )
    shape = F.smooth_l1_loss(stages[-1][:, 2:], target_shape, beta=0.02)
    loss = position + 0.25 * tail + 0.5 * increments + shape_weight * shape
    components = {
        "position_320eq": position,
        "tail_320eq": tail,
        "increments_320eq": increments,
        "relative_shape": shape,
    }

    if normal_weight:
        normal = surface_normal_loss(stages[-1][:, 2:], target_shape)
        loss = loss + normal_weight * normal
        components["surface_normal"] = normal

    if topology_weight:
        topology = orientation_loss(stages[-1][:, :2], target_xy)
        loss = loss + topology_weight * topology
        components["orientation_violation"] = topology

    if line_weight or cycle_weight:
        label_components = label_cycle_losses(
            stages[-1][:, :2],
            target_xy,
            batch["material_uv"],
            batch["label_support"],
        )
        loss = loss + line_weight * label_components["label_line_paper320"]
        loss = loss + cycle_weight * label_components["label_cycle_paper320"]
        loss = (
            loss
            + (line_weight + cycle_weight) * label_components["label_escape_paper320"]
        )
        components.update(label_components)

    return loss, components


@torch.no_grad()
def validate_native_grid(model, boundary_model, pages, native_rgb_root):
    """Score the raw learned lattice; full rectification is evaluated separately."""
    if len(pages) != 126:
        raise ValueError("Native development selection requires all 126 captures")

    model.eval()
    material = unit_lattice(model.config.grid_hw).reshape(-1, 2)
    pooled_source = []
    pooled_normalized = []
    records = []

    for index, entry in enumerate(pages.entries):
        image, _, reference_xy, _ = native_validation_composition(
            pages, index, native_rgb_root, isotropic_augmentation=True
        )
        record = {"id": entry["id"], "input_hw": list(image.shape[:2])}

        try:
            boundary = predict_boundary(boundary_model, image)
            grid = predict_backward_map(model, image, boundary)["xy"]
            corners = cell_jacobians(
                torch.from_numpy(grid.transpose(2, 0, 1).copy())[None]
            )

            if not (corners > 0).all():
                raise ValueError("Raw learned coordinate grid folds or overlaps")

            corners = reference_xy[[0, 0, -1, -1], [0, -1, -1, 0]]
            origin = int(np.argmin(corners.sum(axis=-1)))
            reference = np.rot90(reference_xy, origin).copy()
            expected = sample_grid(reference, material).reshape(grid.shape)
            delta = grid - expected
            source = np.linalg.norm(delta, axis=-1).ravel()
            normalized = np.linalg.norm(
                delta * (320 / np.asarray(image.shape[:2][::-1])), axis=-1
            ).ravel()
            record["status"] = "ok"
        except ValueError as error:
            source = np.full(len(material), np.hypot(*image.shape[:2]))
            normalized = np.full(len(material), np.hypot(320, 320))
            record.update(status="rejected", reason=str(error))

        record["source_px"] = distribution(source)
        record["320eq_px"] = distribution(normalized)
        records.append(record)
        pooled_source.extend(source.tolist())
        pooled_normalized.extend(normalized.tolist())

    return {
        "captures": len(records),
        "rejected": sum(record["status"] != "ok" for record in records),
        "source_px_all_captures": distribution(pooled_source),
        "320eq_px_all_captures": distribution(pooled_normalized),
        "metric_scope": "model sampling lattice before classical page-boundary correction",
        "qualifies_end_to_end_target": False,
        "per_sample": records,
    }


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def create_geometry_model(
    architecture,
    *,
    input_size=512,
    iterations=4,
    neighborhood_radius=0,
    spatial_initialization=False,
    encoder_width=1,
    hidden_channels=32,
    feature_channels=24,
    image_latent=256,
    dense_channels=32,
    attention_layers=0,
    attention_position="none",
    coordinate_channels=False,
    coarse_checkpoint=None,
):
    if architecture == "progressive":
        if (
            coarse_checkpoint is not None
            or attention_layers
            or attention_position != "none"
            or coordinate_channels
            or neighborhood_radius
            or spatial_initialization
            or encoder_width != 1
            or feature_channels != 24
            or image_latent != 256
        ):
            raise ValueError("Progressive maps require their own spatial settings")

        from oneshotscan.geometry.progressive_map import (
            ProgressiveMap,
            ProgressiveMapConfig,
        )

        return ProgressiveMap(
            ProgressiveMapConfig(
                input_size=input_size,
                base_channels=dense_channels,
                hidden_channels=hidden_channels,
                iterations=iterations,
            )
        )

    if architecture in {
        "rectified-residual",
        "local-correspondence",
        "line-field",
        "straight-field",
        "line-followup",
        "straight-followup",
    }:
        if (
            coarse_checkpoint is None
            or attention_layers
            or attention_position != "none"
            or coordinate_channels
            or neighborhood_radius
            or spatial_initialization
            or encoder_width != 1
            or hidden_channels != 32
            or feature_channels != 24
            or image_latent != 256
        ):
            raise ValueError(
                "Coarse-conditioned refinement requires a coarse checkpoint and its own settings"
            )

        from oneshotscan.geometry.dense_map import load_dense_checkpoint
        from oneshotscan.geometry.rectified_residual import (
            RectifiedResidualConfig,
            RectifiedResidualMap,
        )

        if architecture in {"line-followup", "straight-followup"}:
            from oneshotscan.geometry.line_conditioned import (
                LineConditionedResidualMap,
            )
            from oneshotscan.geometry.line_field import LineFieldMap
            from oneshotscan.geometry.straight_field import StraightFieldMap

            detector, _ = load_dense_checkpoint(coarse_checkpoint)
            detector_types = {
                "line-followup": LineFieldMap,
                "straight-followup": StraightFieldMap,
            }
            detector_name = architecture.replace("-followup", "-field")

            if type(detector) is not detector_types[architecture]:
                raise ValueError(f"Follow-up requires a {detector_name} checkpoint")

            return LineConditionedResidualMap(
                detector,
                RectifiedResidualConfig(
                    input_size=input_size, base_channels=dense_channels
                ),
            )

        coarse, _ = load_dense_checkpoint(coarse_checkpoint)

        if architecture == "straight-field":
            from oneshotscan.geometry.straight_field import (
                StraightFieldConfig,
                StraightFieldMap,
            )

            return StraightFieldMap(
                coarse,
                StraightFieldConfig(
                    input_size=input_size, base_channels=dense_channels
                ),
            )

        if architecture == "line-field":
            from oneshotscan.geometry.line_field import (
                LineFieldConfig,
                LineFieldMap,
            )

            return LineFieldMap(
                coarse,
                LineFieldConfig(input_size=input_size, base_channels=dense_channels),
            )

        if architecture == "local-correspondence":
            from oneshotscan.geometry.local_correspondence import (
                LocalCorrespondenceConfig,
                LocalCorrespondenceMap,
            )

            return LocalCorrespondenceMap(
                coarse,
                LocalCorrespondenceConfig(
                    input_size=input_size, base_channels=dense_channels
                ),
            )

        return RectifiedResidualMap(
            coarse,
            RectifiedResidualConfig(
                input_size=input_size, base_channels=dense_channels
            ),
        )

    if coarse_checkpoint is not None:
        raise ValueError(
            "A coarse checkpoint applies only to coarse-conditioned refinement architectures"
        )

    if architecture == "spatial-correspondence":
        if (
            attention_layers
            or attention_position != "none"
            or coordinate_channels
            or neighborhood_radius
            or spatial_initialization
            or encoder_width != 1
            or hidden_channels != 32
            or feature_channels != 24
            or image_latent != 256
        ):
            raise ValueError("Source correspondence requires its own encoder settings")

        from oneshotscan.geometry.spatial_correspondence import (
            SpatialCorrespondenceConfig,
            SpatialCorrespondenceMap,
        )

        return SpatialCorrespondenceMap(
            SpatialCorrespondenceConfig(
                input_size=input_size,
                grid_rows=177,
                grid_cols=121,
                base_channels=dense_channels,
            )
        )

    if architecture == "recurrent":
        if attention_layers or attention_position != "none" or coordinate_channels:
            raise ValueError("Spatial attention settings require a direct U-Net")

        return RecurrentBackwardNet(
            RecurrentMapConfig(
                input_size=input_size,
                iterations=iterations,
                neighborhood_radius=neighborhood_radius,
                spatial_initialization=spatial_initialization,
                encoder_width=encoder_width,
                hidden_channels=hidden_channels,
                feature_channels=feature_channels,
                image_latent=image_latent,
            )
        )

    if architecture not in {
        "unet",
        "unet-forward",
        "projective-unet",
        "joint-inverse",
        "dilated-surface",
        "paper-attention",
        "fold-regions",
        "differential",
    }:
        raise ValueError("Unknown sampling-map architecture")

    if (
        neighborhood_radius != 0
        or spatial_initialization
        or encoder_width != 1
        or hidden_channels != 32
        or feature_channels != 24
        or image_latent != 256
    ):
        raise ValueError("Recurrent-only settings do not apply to the direct U-Net")

    from oneshotscan.geometry.dense_map import (
        DenseBackwardUNet,
        DenseForwardUNet,
        DenseMapConfig,
    )

    model_types = {"unet": DenseBackwardUNet, "unet-forward": DenseForwardUNet}
    config_type = DenseMapConfig

    if architecture == "projective-unet":
        from oneshotscan.geometry.projective_map import (
            ProjectiveBackwardMap,
            ProjectiveMapConfig,
        )

        model_types["projective-unet"] = ProjectiveBackwardMap
        config_type = ProjectiveMapConfig

    if architecture == "joint-inverse":
        from oneshotscan.geometry.joint_inverse import JointInverseMap

        return JointInverseMap(
            DenseMapConfig(
                input_size=input_size,
                grid_rows=177,
                grid_cols=121,
                base_channels=dense_channels,
                attention_layers=attention_layers,
                attention_position=attention_position,
                coordinate_channels=coordinate_channels,
            )
        )

    if architecture == "dilated-surface":
        from oneshotscan.geometry.dilated_surface import DilatedSurfaceMap

        model_types["dilated-surface"] = DilatedSurfaceMap

    if architecture == "paper-attention":
        from oneshotscan.geometry.paper_attention import (
            PaperAttentionConfig,
            PaperAttentionMap,
        )

        model_types["paper-attention"] = PaperAttentionMap
        config_type = PaperAttentionConfig

    if architecture == "fold-regions":
        from oneshotscan.geometry.fold_regions import (
            FoldRegionConfig,
            FoldRegionMap,
        )

        model_types["fold-regions"] = FoldRegionMap
        config_type = FoldRegionConfig

    if architecture == "differential":
        from oneshotscan.geometry.differential_map import (
            DifferentialBackwardMap,
            DifferentialMapConfig,
        )

        model_types["differential"] = DifferentialBackwardMap
        config_type = DifferentialMapConfig

    return model_types[architecture](
        config_type(
            input_size=input_size,
            base_channels=dense_channels,
            attention_layers=attention_layers,
            attention_position=attention_position,
            coordinate_channels=coordinate_channels,
        )
    )


def save_geometry_checkpoint(path, model, metadata):
    from oneshotscan.geometry.progressive_map import (
        ProgressiveMap,
        save_progressive_checkpoint,
    )

    if isinstance(model, ProgressiveMap):
        save_progressive_checkpoint(path, model, metadata)
        return

    from oneshotscan.geometry.projective_map import (
        ProjectiveBackwardMap,
        save_projective_checkpoint,
    )

    if isinstance(model, ProjectiveBackwardMap):
        save_projective_checkpoint(path, model, metadata)
        return

    from oneshotscan.geometry.straight_field import (
        StraightFieldMap,
        save_straight_field_checkpoint,
    )

    if isinstance(model, StraightFieldMap):
        save_straight_field_checkpoint(path, model, metadata)
        return

    from oneshotscan.geometry.line_conditioned import (
        LineConditionedResidualMap,
        save_line_conditioned_checkpoint,
    )

    if isinstance(model, LineConditionedResidualMap):
        save_line_conditioned_checkpoint(path, model, metadata)
        return

    from oneshotscan.geometry.rectified_residual import (
        RectifiedResidualMap,
        save_rectified_residual_checkpoint,
    )

    from oneshotscan.geometry.local_correspondence import (
        LocalCorrespondenceMap,
        save_local_correspondence_checkpoint,
    )

    from oneshotscan.geometry.line_field import (
        LineFieldMap,
        save_line_field_checkpoint,
    )

    if isinstance(model, LocalCorrespondenceMap):
        save_local_correspondence_checkpoint(path, model, metadata)
        return

    if isinstance(model, LineFieldMap):
        save_line_field_checkpoint(path, model, metadata)
        return

    if isinstance(model, RectifiedResidualMap):
        save_rectified_residual_checkpoint(path, model, metadata)
        return

    if isinstance(model, RecurrentBackwardNet):
        save_recurrent_checkpoint(path, model, metadata)
        return

    from oneshotscan.geometry.dense_map import (
        DenseBackwardUNet,
        save_dense_checkpoint,
    )
    from oneshotscan.geometry.dilated_surface import DilatedSurfaceMap
    from oneshotscan.geometry.paper_attention import PaperAttentionMap
    from oneshotscan.geometry.spatial_correspondence import SpatialCorrespondenceMap

    if not isinstance(
        model,
        (
            DenseBackwardUNet,
            DilatedSurfaceMap,
            PaperAttentionMap,
            SpatialCorrespondenceMap,
        ),
    ):
        raise ValueError("Unsupported sampling-map architecture")

    save_dense_checkpoint(path, model, metadata)


def initialize_geometry(model, checkpoint):
    if isinstance(model, RecurrentBackwardNet):
        initialize_recurrent(model, checkpoint)
        return

    from oneshotscan.geometry.dense_map import load_dense_checkpoint

    previous, _ = load_dense_checkpoint(checkpoint)
    from oneshotscan.geometry.differential_map import (
        DifferentialBackwardMap,
        initialize_from_coordinate_model,
    )

    if isinstance(model, DifferentialBackwardMap):
        initialize_from_coordinate_model(model, previous)
        return

    if type(previous) is not type(model) or previous.config != model.config:
        raise ValueError(
            "Direct U-Net initialization requires matching configuration and direction"
        )

    model.load_state_dict(previous.state_dict(), strict=True)


def train_geometry(
    manifest,
    boundary,
    native_rgb_root,
    output,
    *,
    steps=8000,
    batch_size=4,
    input_size=512,
    iterations=4,
    learning_rate=0.001,
    resume=False,
    initial_checkpoint=None,
    neighborhood_radius=0,
    spatial_initialization=False,
    topology_weight=0.0,
    encoder_width=1,
    hidden_channels=32,
    feature_channels=24,
    image_latent=256,
    architecture="recurrent",
    dense_channels=32,
    attention_layers=0,
    attention_position="none",
    coordinate_channels=False,
    coarse_checkpoint=None,
    content_weight=0.0,
    content_size=256,
    shape_weight=2.0,
    normal_weight=0.0,
    source_warp="none",
    line_weight=0.0,
    cycle_weight=0.0,
):
    from oneshotscan.data.source_warps import validate_policy

    validate_policy(source_warp, "train")

    if (
        type(content_weight) not in (int, float)
        or not np.isfinite(content_weight)
        or not 0 <= content_weight <= 100
        or type(content_size) is not int
        or not 16 <= content_size <= 512
        or content_size % 4
    ):
        raise ValueError("Content supervision needs a valid weight and sampling size")

    validate_surface_weights(shape_weight, normal_weight)
    validate_label_weights(line_weight, cycle_weight)

    if architecture == "unet-forward" and (line_weight or cycle_weight):
        raise ValueError("Label consistency currently requires a backward map")

    if architecture == "unet-forward" and (shape_weight != 2 or normal_weight):
        raise ValueError("Custom surface weights require a backward-map model")

    if content_weight and architecture == "unet-forward":
        raise ValueError("Content supervision currently requires a backward map")

    if not torch.cuda.is_available():
        raise RuntimeError("Geometry training requires the authorized remote GPU")

    if (
        type(steps) is not int
        or steps < 1
        or type(batch_size) is not int
        or not 1 <= batch_size <= 16
        or not np.isfinite(learning_rate)
        or not 0 < learning_rate <= 0.01
        or not np.isfinite(topology_weight)
        or not 0 <= topology_weight <= 10
    ):
        raise ValueError("Invalid geometry training budget or learning rate")

    output = Path(output)

    if not resume and output.exists():
        raise FileExistsError("Geometry training requires a fresh output directory")

    if resume and not (output / "latest.pt").exists():
        raise FileNotFoundError("Geometry recovery checkpoint is missing")

    torch.manual_seed(743)
    np.random.seed(743)
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    torch.cuda.set_per_process_memory_fraction(0.45)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    model = create_geometry_model(
        architecture,
        input_size=input_size,
        iterations=iterations,
        neighborhood_radius=neighborhood_radius,
        spatial_initialization=spatial_initialization,
        encoder_width=encoder_width,
        hidden_channels=hidden_channels,
        feature_channels=feature_channels,
        image_latent=image_latent,
        dense_channels=dense_channels,
        attention_layers=attention_layers,
        attention_position=attention_position,
        coordinate_channels=coordinate_channels,
        coarse_checkpoint=coarse_checkpoint,
    )
    config = model.config
    training = ForegroundPages(
        manifest,
        "train",
        input_size=input_size,
        boundary_checkpoint=boundary,
        boundary_device="cuda",
        seed=743,
        isotropic_augmentation=True,
        source_warp=source_warp,
    )
    validation = RGBPages(manifest, "validation", seed=743)
    sources = sorted({entry["source_dataset"] for entry in training.pages.entries})

    if set(sources) != {"doc3d", "uvdoc-raw"}:
        raise ValueError("Geometry experiments require mixed Doc3D and UVDoc training")

    train_groups = {entry["geometry_id"] for entry in training.pages.entries}
    validation_groups = {entry["geometry_id"] for entry in validation.entries}

    if len(validation) != 126 or train_groups & validation_groups:
        raise ValueError(
            "Require all 126 held-out captures and disjoint geometry groups"
        )

    native_rgb_root = Path(native_rgb_root).resolve()

    for index in range(len(validation)):
        native_rgb_path(validation, index, native_rgb_root)

    if initial_checkpoint is not None:
        initialize_geometry(model, initial_checkpoint)

    model.cuda().train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=learning_rate * 0.05
    )
    order = BatchOrder(len(training), batch_size, 743)
    source_root = Path(__file__).resolve().parents[1]
    metadata = {
        "architecture": architecture,
        "training_sources": sources,
        "manifest_sha256": sha256(manifest),
        "boundary_sha256": sha256(boundary),
        "source_sha256": {
            str(path.relative_to(source_root)): sha256(path)
            for path in sorted(source_root.rglob("*.py"))
        },
        "config": asdict(config),
        "steps": steps,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "initial_checkpoint_sha256": (
            None if initial_checkpoint is None else sha256(initial_checkpoint)
        ),
        "topology_weight": topology_weight,
        "topology_supervision": "all four bilinear-cell corner Jacobians",
        "raw_grid_selection_guard": "strictly positive Jacobians at every cell corner",
        "seed": 743,
        "input_contract": "ordinary unmarked RGB and its RGB-predicted boundary",
        "mapping_formulation": (
            "image-aligned material UV followed by classical inversion"
            if architecture == "unet-forward"
            else "direct material-to-source sampling lattice"
        ),
        "training_boundary": "predicted",
        "training_composition": "isotropic augmentation in the verified cached frame",
        "selection_frame": "all 126 original native captures; isotropic augmentation",
        "selection_metric": "raw grid source-pixel p95, then median; failures included",
        "end_to_end_qualification": "requires the unchanged complete native rectification evaluator",
        "train_geometries": sorted(train_groups),
        "validation_geometries": sorted(validation_groups),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }
    if source_warp != "none":
        metadata["source_warp"] = source_warp
        metadata["source_warp_probability"] = 0.75
        metadata["source_warp_scope"] = (
            "exactly labeled image-plane augmentation of training captures; "
            "material coordinates and surface XYZ retained; "
            "no new physical capture or camera calibration claimed"
        )

    if shape_weight != 2 or normal_weight:
        metadata["relative_shape_weight"] = shape_weight
        metadata["surface_normal_weight"] = normal_weight
        metadata["surface_weight_units"] = (
            "relative shape against position loss in 320-equivalent pixels"
        )

    if line_weight or cycle_weight:
        metadata["label_line_weight"] = line_weight
        metadata["label_cycle_weight"] = cycle_weight
        metadata["label_consistency_scope"] = (
            "training-only dense forward UV labels composed with the predicted "
            "backward map; row/column deviation and absolute paper UV cycle"
        )
        metadata["label_consistency_units"] = "normalized paper UV multiplied by 320"
        metadata["label_consistency_support"] = (
            "fully supported target/predicted taps; support-escape penalty; "
            "ordinary coordinate loss retained on every node"
        )

    if coarse_checkpoint is not None:
        metadata["coarse_checkpoint_sha256"] = sha256(coarse_checkpoint)
        metadata["coarse_config"] = asdict(model.coarse.config)
        metadata["mapping_formulation"] = model.describe_mapping()
        metadata["trainable_parameters"] = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )

    if architecture == "local-correspondence":
        metadata["correspondence_cross_entropy_weight"] = 1.0
        metadata["correspondence_targets"] = (
            "all training queries; Gaussian labels over local source candidates; "
            "out-of-window targets retained"
        )

    if architecture == "spatial-correspondence":
        metadata["correspondence_cross_entropy_weight"] = model.config.likelihood_weight
        metadata["correspondence_targets"] = (
            "all paper queries; bilinear source-cell labels; continuous coordinates "
            "remain unclipped in the geometry objective and evaluation"
        )
        metadata["mapping_formulation"] = (
            "global source-location distributions and spatially conditioned refinement"
        )

    if content_weight:
        metadata["content_weight"] = content_weight
        metadata["content_size"] = content_size
        metadata["content_supervision"] = (
            "training-only paired warps of detached source RGB; "
            "multiscale intensity and gradients; reference-only support"
        )

    if architecture == "fold-regions":
        metadata["fold_detection_loss_weight"] = 0.2
        metadata["fold_label_scope"] = "training-only material normal changes"

    if architecture == "differential":
        metadata["derivative_supervision_weight"] = 0.5
        metadata["derivative_label_scope"] = (
            "training-only finite differences of material-to-photo coordinates"
        )

    output.mkdir(parents=True, exist_ok=resume)

    if not resume:
        write_json(output / "metadata.json", metadata)

    first_step = 1
    best_score = (float("inf"), float("inf"))
    best_step = 0
    rejections = []
    seen_sources = Counter()
    seen_ids = set()
    samples_seen = 0
    elapsed_before = 0.0

    if resume:
        completed_step, recovered = restore_progress(
            output / "latest.pt",
            metadata=metadata,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            order=order,
            dataset_rng=training.pages.rng,
        )
        first_step = completed_step + 1
        best_score = tuple(recovered["best_score"])
        best_step = recovered["best_step"]
        rejections = recovered["rejections"]
        seen_sources.update(recovered["seen_sources"])
        seen_ids.update(recovered["seen_ids"])
        samples_seen = recovered["samples_seen"]
        elapsed_before = recovered["elapsed_seconds"]

    started = time.perf_counter()

    with (output / "train.jsonl").open("a" if resume else "w") as log:
        for step in range(first_step, steps + 1):

            def record_rejection(item):
                record = {"step": step, **item}
                rejections.append(record)
                log.write(json.dumps({"event": "capture_rejected", **record}) + "\n")
                log.flush()

            batch = next_accepted_batch(
                training,
                order,
                collate_foregrounds,
                record_rejection=record_rejection,
            )
            samples_seen += len(batch["image"])
            seen_sources.update(batch["source_dataset"])
            seen_ids.update(batch["id"])
            tensors = {
                name: value.cuda() if torch.is_tensor(value) else value
                for name, value in batch.items()
            }
            model.train()
            fold_probability = None
            derivative_fields = None
            correspondence_distributions = None

            if architecture == "fold-regions":
                stages, fold_probability = model.training_predictions_with_folds(
                    tensors["image"], tensors["mask"]
                )
            elif architecture in {"line-field", "straight-field"}:
                stages, line_fields = model.training_predictions_with_lines(
                    tensors["image"], tensors["mask"]
                )
            elif architecture in {"local-correspondence", "spatial-correspondence"}:
                stages, correspondence_distributions = (
                    model.training_predictions_with_distributions(
                        tensors["image"], tensors["mask"]
                    )
                )
            elif architecture == "differential":
                field, horizontal, vertical = model.fields_with_derivatives(
                    tensors["image"], tensors["mask"]
                )
                derivative_fields = (horizontal, vertical)
                stages = [field]
            elif architecture == "joint-inverse":
                stages, joint_forward = model.joint_predictions(
                    tensors["image"], tensors["mask"]
                )
            else:
                stages = model.training_predictions(tensors["image"], tensors["mask"])

            if architecture == "unet-forward":
                from oneshotscan.geometry.forward_map_loss import (
                    forward_mapping_loss,
                )

                loss, components = forward_mapping_loss(
                    stages, tensors, topology_weight=topology_weight
                )
            else:
                loss, components = mapping_loss(
                    stages,
                    tensors,
                    topology_weight=topology_weight,
                    shape_weight=shape_weight,
                    normal_weight=normal_weight,
                    line_weight=line_weight,
                    cycle_weight=cycle_weight,
                )

            if architecture == "joint-inverse":
                from oneshotscan.geometry.joint_inverse import joint_forward_loss

                forward_loss, forward_components = joint_forward_loss(
                    joint_forward, stages, tensors
                )
                loss = loss + forward_loss
                components.update(forward_components)

            if architecture in {"line-field", "straight-field"}:
                line_loss, line_components = model.line_loss(tensors, line_fields)
                loss = loss + line_loss
                components.update(line_components)

            if correspondence_distributions is not None:
                if architecture == "spatial-correspondence":
                    from oneshotscan.geometry.spatial_correspondence import (
                        correspondence_supervision,
                    )
                else:
                    from oneshotscan.geometry.local_correspondence import (
                        correspondence_supervision,
                    )

                target_xy, _, _ = coordinate_targets(tensors, stages[-1].shape[-2:])
                likelihood, likelihood_components = correspondence_supervision(
                    correspondence_distributions, target_xy, model.config
                )
                loss = loss + likelihood
                components.update(likelihood_components)

            if content_weight:
                from oneshotscan.geometry.content_loss import (
                    content_alignment_loss,
                )

                target_xy, _, _ = coordinate_targets(tensors, stages[-1].shape[-2:])
                content, content_components = content_alignment_loss(
                    tensors["image"],
                    stages[-1][:, :2],
                    target_xy,
                    tensors["label_support"],
                    output_size=content_size,
                )
                loss = loss + content_weight * content
                components.update(content_components)

            if derivative_fields is not None:
                from oneshotscan.geometry.differential_map import (
                    derivative_supervision,
                )

                target_xy, _, _ = coordinate_targets(tensors, config.grid_hw)
                derivative_loss = derivative_supervision(*derivative_fields, target_xy)
                loss = (
                    loss + metadata["derivative_supervision_weight"] * derivative_loss
                )
                components["derivatives"] = derivative_loss

            if fold_probability is not None:
                from oneshotscan.geometry.fold_regions import (
                    crease_supervision_loss,
                )

                _, target_shape, _ = coordinate_targets(tensors, config.grid_hw)
                fold_loss = crease_supervision_loss(fold_probability, target_shape)
                loss = loss + metadata["fold_detection_loss_weight"] * fold_loss
                components["fold_detection"] = fold_loss

            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite geometry training objective")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            scheduler.step()

            if step == 1 or step % 100 == 0:
                record = {
                    "step": step,
                    "loss": float(loss.detach()),
                    **{
                        name: float(value.detach())
                        for name, value in components.items()
                    },
                }
                log.write(json.dumps(record) + "\n")
                log.flush()

            if step % 1000 == 0 or step == steps:
                result = validate_native_grid(
                    model, training.boundary, validation, native_rgb_root
                )
                write_json(output / f"validation-{step}.json", result)
                native = result["source_px_all_captures"]
                score = (native["p95"], native["median"])
                log.write(
                    json.dumps(
                        {
                            "step": step,
                            "validation": {
                                key: value
                                for key, value in result.items()
                                if key != "per_sample"
                            },
                        }
                    )
                    + "\n"
                )
                log.flush()
                print(
                    json.dumps(
                        {
                            "step": step,
                            "raw_native_grid": native,
                            "rejected": result["rejected"],
                        }
                    ),
                    flush=True,
                )

                if score < best_score:
                    best_score, best_step = score, step
                    save_geometry_checkpoint(
                        output / "best.pt",
                        model,
                        {
                            **metadata,
                            "best_step": step,
                            "best_validation": {
                                key: value
                                for key, value in result.items()
                                if key != "per_sample"
                            },
                        },
                    )

            if step % 100 == 0 or step == steps:
                save_progress(
                    output / "latest.pt",
                    metadata=metadata,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    order=order,
                    dataset_rng=training.pages.rng,
                    step=step,
                    summary={
                        "best_score": best_score,
                        "best_step": best_step,
                        "rejections": rejections,
                        "seen_sources": dict(seen_sources),
                        "seen_ids": sorted(seen_ids),
                        "samples_seen": samples_seen,
                        "elapsed_seconds": elapsed_before
                        + time.perf_counter()
                        - started,
                    },
                )

    summary = {
        "architecture": architecture,
        "best_step": best_step,
        "best_raw_native_grid_p95_source_px": best_score[0],
        "best_raw_native_grid_median_source_px": best_score[1],
        "samples_seen": samples_seen,
        "unique_training_ids_seen": len(seen_ids),
        "seen_sources": dict(seen_sources),
        "training_rejections": rejections,
        "parameters": metadata["parameters"],
        "duration_seconds": elapsed_before + time.perf_counter() - started,
        "duration_seconds_this_invocation": time.perf_counter() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "qualifies_end_to_end_target": False,
    }
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--architecture",
        choices=(
            "recurrent",
            "progressive",
            "unet",
            "unet-forward",
            "projective-unet",
            "joint-inverse",
            "dilated-surface",
            "paper-attention",
            "fold-regions",
            "rectified-residual",
            "local-correspondence",
            "spatial-correspondence",
            "line-field",
            "straight-field",
            "line-followup",
            "straight-followup",
            "differential",
        ),
        default="recurrent",
    )
    parser.add_argument("--dense-channels", type=int, default=32)
    parser.add_argument("--attention-layers", type=int, default=0)
    parser.add_argument("--attention-position", choices=("none", "xy"), default="none")
    parser.add_argument("--coordinate-channels", action="store_true")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--boundary", required=True)
    parser.add_argument("--native-rgb-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--coarse-checkpoint", type=Path)
    parser.add_argument("--neighborhood-radius", type=int, default=0)
    parser.add_argument("--spatial-initialization", action="store_true")
    parser.add_argument("--topology-weight", type=float, default=0.0)
    parser.add_argument("--content-weight", type=float, default=0.0)
    parser.add_argument("--content-size", type=int, default=256)
    parser.add_argument("--shape-weight", type=float, default=2.0)
    parser.add_argument("--normal-weight", type=float, default=0.0)
    parser.add_argument("--line-weight", type=float, default=0.0)
    parser.add_argument("--cycle-weight", type=float, default=0.0)
    parser.add_argument(
        "--source-warp",
        choices=("none", "projective", "projective-hinges"),
        default="none",
    )
    parser.add_argument("--encoder-width", type=int, default=1)
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--feature-channels", type=int, default=24)
    parser.add_argument("--image-latent", type=int, default=256)
    arguments = parser.parse_args()
    result = train_geometry(**vars(arguments))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Image-local, differentiable parameter adaptation from geometric probes.

The inner update uses one RGB image and known transformations generated from
it. Geometry labels enter only a separate training objective. Consistency alone
cannot identify a correct page map: a coherently transformed wrong map also
satisfies it. Each photograph receives independent, disposable fast parameters.
"""

from dataclasses import asdict, dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.func import functional_call
from torch.nn import functional as F

from oneshotscan.geometry.cyclic_equivariance import CyclicConfig, CyclicPageMap


@dataclass(frozen=True)
class AdaptationConfig:
    steps: int = 1
    learning_rate: float = 0.1
    gradient_clip: float = 10.0
    coordinate_scale: float = 640.0
    robust_epsilon: float = 1.0
    probe_seed: int = 49123

    def __post_init__(self):
        values = (
            self.learning_rate,
            self.gradient_clip,
            self.coordinate_scale,
            self.robust_epsilon,
        )

        if (
            type(self.steps) is not int
            or not 1 <= self.steps <= 3
            or any(not math.isfinite(value) or value <= 0 for value in values)
            or self.learning_rate > 1
            or type(self.probe_seed) is not int
            or not 0 <= self.probe_seed < 2**63
        ):
            raise ValueError("Unsupported image-local adaptation configuration")


@dataclass
class AdaptedParameters:
    parameters: dict
    buffers: dict
    before_prediction: tuple
    probe: torch.Tensor
    diagnostics: dict


def probe_homography(seed):
    """Fit the whole source photograph inside a perturbed analysis canvas."""
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("A probe requires a nonnegative bounded integer seed")

    rng = np.random.default_rng(seed)
    angle = rng.uniform(-math.pi / 18, math.pi / 18)
    cosine, sine = math.cos(angle), math.sin(angle)
    matrix = np.array(
        [
            [cosine * rng.uniform(0.9, 1.1), -sine + rng.uniform(-0.05, 0.05), 0],
            [sine + rng.uniform(-0.05, 0.05), cosine * rng.uniform(0.9, 1.1), 0],
            [rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04), 1],
        ],
        dtype=np.float64,
    )
    corners = np.array([[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
    projected = corners @ matrix.T
    projected = projected[:, :2] / projected[:, 2:]
    lower, upper = projected.min(axis=0), projected.max(axis=0)
    scale = 0.88 / (upper - lower).max()
    translation = 0.5 - scale * (lower + upper) / 2
    frame = np.array(
        [[scale, 0, translation[0]], [0, scale, translation[1]], [0, 0, 1]]
    )
    matrix = frame @ matrix

    if not np.isfinite(matrix).all() or np.linalg.det(matrix) <= 0:
        raise ValueError("The deterministic probe did not preserve orientation")

    return matrix


def _matrix_on(matrix, reference):
    matrix = torch.as_tensor(matrix, dtype=reference.dtype, device=reference.device)

    if (
        matrix.shape != (3, 3)
        or not torch.isfinite(matrix).all()
        or torch.linalg.det(matrix).abs() < 1e-8
    ):
        raise ValueError("A geometric probe requires a finite invertible 3x3 matrix")

    return matrix


def transform_positions(positions, matrix):
    """Transform pixel-extent source positions without clipping predictions."""
    if (
        positions.shape[-1:] != (2,)
        or not positions.is_floating_point()
        or not torch.isfinite(positions).all()
    ):
        raise ValueError("Source positions must be finite floating-point pairs")

    matrix = _matrix_on(matrix, positions)
    homogeneous = torch.cat((positions, torch.ones_like(positions[..., :1])), dim=-1)
    projected = homogeneous @ matrix.T
    denominator = projected[..., 2:]

    if (denominator.abs() < 1e-6).any():
        raise ValueError("A predicted position reaches the projective horizon")

    return projected[..., :2] / denominator


def homography_view(image, matrix):
    """Generate a known view of one RGB photograph using pixel-center sampling."""
    if (
        image.ndim != 4
        or image.shape[:2] != (1, 3)
        or image.shape[-1] != image.shape[-2]
        or image.shape[-1] < 2
        or not image.is_floating_point()
        or image.requires_grad
        or not torch.isfinite(image).all()
        or image.min() < 0
        or image.max() > 1
    ):
        raise ValueError("A probe requires one fixed, square RGB image in [0, 1]")

    matrix = _matrix_on(matrix, image)
    edge = image.shape[-1]
    axis = (torch.arange(edge, device=image.device, dtype=image.dtype) + 0.5) / edge
    v, u = torch.meshgrid(axis, axis, indexing="ij")
    positions = torch.stack((u, v), dim=-1)
    source = transform_positions(positions, torch.linalg.inv(matrix))
    grid = (2 * source - 1)[None]
    band = max(1, edge // 10)
    corners = torch.stack(
        [
            image[..., :band, :band].mean(dim=(-2, -1)),
            image[..., :band, -band:].mean(dim=(-2, -1)),
            image[..., -band:, :band].mean(dim=(-2, -1)),
            image[..., -band:, -band:].mean(dim=(-2, -1)),
        ]
    )
    background = corners.mean(dim=0)[..., None, None]
    sampled = F.grid_sample(
        image - background,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )

    return (sampled + background).clamp(0, 1)


def consistency_loss(original, transformed, matrix, config):
    """Compare two predictions after removing the known image transformation."""
    original_map, original_aspect = original
    transformed_map, transformed_aspect = transformed

    if (
        original_map.ndim != 4
        or original_map.shape[0] != 1
        or original_map.shape[-1] != 2
        or original_map.shape != transformed_map.shape
        or original_map.shape[1] != original_map.shape[2]
        or original_aspect.shape != (1,)
        or transformed_aspect.shape != (1,)
        or not torch.isfinite(original_map).all()
        or not torch.isfinite(transformed_map).all()
        or not torch.isfinite(original_aspect).all()
        or not torch.isfinite(transformed_aspect).all()
    ):
        raise ValueError("Consistency requires two finite single-image predictions")

    matrix = _matrix_on(matrix, original_map)
    restored = transform_positions(transformed_map, torch.linalg.inv(matrix))
    alternatives, point_terms, aspect_terms = [], [], []

    for turns in range(4):
        candidate = torch.rot90(restored, turns, dims=(1, 2))
        residual = (original_map - candidate) * config.coordinate_scale
        distances = (
            torch.sqrt(residual.square().sum(dim=-1) + config.robust_epsilon**2)
            - config.robust_epsilon
        )
        point = distances.mean()
        aspect = (original_aspect - (-1) ** turns * transformed_aspect).abs().mean()
        alternatives.append(point + aspect)
        point_terms.append(point)
        aspect_terms.append(aspect)

    loss, selected = torch.stack(alternatives).min(dim=0)
    diagnostics = {
        "mapping_consistency_analysis640_px": torch.stack(point_terms)[selected],
        "absolute_log_aspect_consistency": torch.stack(aspect_terms)[selected],
        "selected_material_turns": selected,
    }

    return loss, diagnostics


def normalization_parameter_names(model):
    names = []

    for module_name, module in model.named_modules():
        if isinstance(module, nn.GroupNorm):
            for name, _ in module.named_parameters(recurse=False):
                names.append(f"{module_name}.{name}" if module_name else name)

    if not names:
        raise ValueError("The learner has no group-normalization fast parameters")

    return tuple(names)


def functional_prediction(model, parameters, buffers, image):
    return functional_call(model, (parameters, buffers), (image,), strict=True)


def adapt_parameters(model, image, matrix, config, *, differentiable=False):
    """Return disposable fast parameters; this function accepts no geometry labels."""
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise ValueError("Image-local updates require an isolated gradient context")

    fast_names = normalization_parameter_names(model)
    source_parameters = dict(model.named_parameters())
    buffers = {name: value.clone() for name, value in model.named_buffers()}

    if differentiable:
        parameters = dict(source_parameters)
    else:
        parameters = {
            name: value.detach().clone().requires_grad_(name in fast_names)
            for name, value in source_parameters.items()
        }

    if any(not parameters[name].requires_grad for name in fast_names):
        raise ValueError("Fast normalization parameters must permit differentiation")

    probe = homography_view(image, matrix)
    trace = []
    before = None

    for _ in range(config.steps):
        original = functional_prediction(model, parameters, buffers, image)
        transformed = functional_prediction(model, parameters, buffers, probe)
        loss, _ = consistency_loss(original, transformed, matrix, config)

        if before is None:
            before = tuple(value.detach().clone() for value in original)

        gradients = torch.autograd.grad(
            loss,
            [parameters[name] for name in fast_names],
            create_graph=differentiable,
        )
        squared_norm = sum(gradient.square().sum() for gradient in gradients)
        gradient_norm = torch.sqrt(squared_norm + 1e-12)
        multiplier = (config.gradient_clip / gradient_norm).clamp(max=1)

        if not torch.isfinite(loss) or not torch.isfinite(gradient_norm):
            raise ValueError("An image-local update became nonfinite")

        updated = dict(parameters)

        for name, gradient in zip(fast_names, gradients):
            value = parameters[name] - config.learning_rate * multiplier * gradient

            if not differentiable:
                value = value.detach().requires_grad_(True)

            updated[name] = value

        parameters = updated
        trace.append(
            {
                "self_supervised_loss": loss.detach(),
                "gradient_norm_before_clip": gradient_norm.detach(),
            }
        )

    delta_squared = sum(
        (parameters[name] - source_parameters[name]).square().sum()
        for name in fast_names
    )
    diagnostics = {
        "steps": config.steps,
        "fast_parameter_names": fast_names,
        "fast_parameter_delta_norm": torch.sqrt(delta_squared).detach(),
        "trace": trace,
        "geometry_annotation_access": False,
        "cross_image_parameter_carryover": False,
    }

    return AdaptedParameters(parameters, buffers, before, probe, diagnostics)


def save_adaptation_model(path, model, config, regime):
    if model.config.mode != "conventional-control" or regime not in ("meta", "joint"):
        raise ValueError("The experiment requires its shared conventional learner")

    torch.save(
        {
            "schema": "oneshotscan-meta-adaptation-v1",
            "learner_configuration": asdict(model.config),
            "adaptation_configuration": asdict(config),
            "regime": regime,
            "state_dict": model.state_dict(),
        },
        path,
    )


def load_adaptation_model(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)

    if payload.get("schema") != "oneshotscan-meta-adaptation-v1":
        raise ValueError("Unknown meta-adaptation checkpoint schema")

    learner = CyclicConfig(**payload["learner_configuration"])
    config = AdaptationConfig(**payload["adaptation_configuration"])
    regime = payload["regime"]

    if learner.mode != "conventional-control" or regime not in ("meta", "joint"):
        raise ValueError("Unsupported meta-adaptation learner or training regime")

    model = CyclicPageMap(learner)
    model.load_state_dict(payload["state_dict"], strict=True)

    return model, config, regime

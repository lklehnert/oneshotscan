"""Weight-free rectification by the coding cost of sampled ink patterns."""

from dataclasses import dataclass
import zlib

import cv2
import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class InkCodingConfig:
    analysis_hw: tuple[int, int] = (384, 288)
    control_hw: tuple[int, int] = (5, 5)
    maximum_evaluations: int = 160
    maximum_displacement_fraction: float = 0.04

    def __post_init__(self):
        if (
            not isinstance(self.analysis_hw, (tuple, list))
            or len(self.analysis_hw) != 2
            or any(type(size) is not int or size < 32 for size in self.analysis_hw)
            or not isinstance(self.control_hw, (tuple, list))
            or len(self.control_hw) != 2
            or any(type(size) is not int or size < 3 for size in self.control_hw)
            or type(self.maximum_evaluations) is not int
            or self.maximum_evaluations < 1
            or not 0 < self.maximum_displacement_fraction <= 0.1
        ):
            raise ValueError(
                "Valid analysis, control and optimization bounds are required"
            )


def source_ink(photo):
    image = np.asarray(photo, dtype=np.float32)

    if (
        image.ndim != 3
        or image.shape[-1] != 3
        or not np.isfinite(image).all()
        or image.min() < 0
        or image.max() > 1
    ):
        raise ValueError("Finite RGB values in [0, 1] are required")

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    diameter = max(9, round(min(gray.shape) / 30) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    bright = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    bright = cv2.GaussianBlur(bright, (0, 0), max(1, diameter / 3))
    return np.clip(1 - gray / np.maximum(bright, 0.08), 0, 1).astype(np.float32)


def coding_cost(ink):
    """Measure a fixed two-axis binary coding cost; lower is preferred."""
    values = np.asarray(ink, dtype=np.float32)

    if (
        values.ndim != 2
        or min(values.shape) < 8
        or not np.isfinite(values).all()
        or values.min() < 0
        or values.max() > 1
    ):
        raise ValueError("A finite 2D ink field in [0, 1] is required")

    bits = values > 0.2
    across = np.packbits(bits, axis=1).tobytes()
    down = np.packbits(bits.T, axis=1).tobytes()
    encoded_bits = 8 * (len(zlib.compress(across, 6)) + len(zlib.compress(down, 6)))
    return encoded_bits / values.size


def displaced_mesh(base, parameters, control_hw, source_hw):
    base = np.asarray(base, dtype=np.float64)
    controls = np.zeros((*control_hw, 2), dtype=np.float64)
    controls[1:-1, 1:-1] = np.asarray(parameters).reshape(
        control_hw[0] - 2, control_hw[1] - 2, 2
    )
    displacement = cv2.resize(
        controls, base.shape[1::-1], interpolation=cv2.INTER_CUBIC
    )
    displacement *= np.asarray(source_hw[::-1])
    displacement[[0, -1], :] = 0
    displacement[:, [0, -1]] = 0
    return base + displacement


def _determinants(mesh):
    upper_left = mesh[:-1, :-1]
    upper_right = mesh[:-1, 1:]
    lower_left = mesh[1:, :-1]
    lower_right = mesh[1:, 1:]
    horizontal = (upper_right - upper_left, lower_right - lower_left)
    vertical = (lower_left - upper_left, lower_right - upper_right)
    determinants = []

    for across in horizontal:
        for down in vertical:
            determinants.append(
                across[..., 0] * down[..., 1] - across[..., 1] * down[..., 0]
            )

    return np.stack(determinants, axis=-1)


def optimize_ink_mesh(photo, base_mesh, config=InkCodingConfig()):
    """Keep all four inferred sides fixed and optimize the interior source map."""
    ink = source_ink(photo)
    base = np.asarray(base_mesh, dtype=np.float64)

    if (
        base.ndim != 3
        or base.shape[-1] != 2
        or min(base.shape[:2]) < 3
        or not np.isfinite(base).all()
    ):
        raise ValueError("A finite complete source-coordinate mesh is required")

    output_wh = config.analysis_hw[::-1]
    base_determinants = _determinants(base)
    stable_cells = np.abs(base_determinants) > 1e-6
    count = (config.control_hw[0] - 2) * (config.control_hw[1] - 2) * 2
    initial = np.zeros(count, dtype=np.float64)
    best = {"parameters": initial.copy(), "cost": float("inf")}
    history = []

    def sampled_ink(mesh):
        points = cv2.resize(mesh, output_wh, interpolation=cv2.INTER_LINEAR)
        return cv2.remap(
            ink,
            points[..., 0].astype(np.float32),
            points[..., 1].astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    baseline = sampled_ink(base)
    reference_mass = max(float(baseline.mean()), 1e-5)
    reference_cost = coding_cost(baseline)

    def objective(parameters):
        evaluations[0] += 1
        mesh = displaced_mesh(base, parameters, config.control_hw, ink.shape)
        changed = (_determinants(mesh) * base_determinants <= 0) & stable_cells
        outside = (
            (mesh[..., 0] < -0.5)
            | (mesh[..., 0] > ink.shape[1] - 0.5)
            | (mesh[..., 1] < -0.5)
            | (mesh[..., 1] > ink.shape[0] - 0.5)
        )

        if changed.any() or outside.any():
            return 1000 + float(changed.mean()) + float(outside.mean())

        sampled = sampled_ink(mesh)
        relative_mass = abs(float(sampled.mean()) - reference_mass) / reference_mass
        mass_penalty = 20 * max(relative_mass - 0.05, 0) ** 2
        regularizer = 0.02 * float(np.mean(parameters**2))
        cost = coding_cost(sampled) + mass_penalty + regularizer

        if cost < best["cost"]:
            best.update(parameters=np.asarray(parameters).copy(), cost=cost)
            history.append({"evaluation": evaluations[0], "cost": cost})

        return cost

    evaluations = [0]
    objective(initial)
    bound = config.maximum_displacement_fraction
    optimizer_success = False

    if config.maximum_evaluations > 1:
        result = minimize(
            objective,
            initial,
            method="Powell",
            bounds=[(-bound, bound)] * count,
            options={
                "maxfev": config.maximum_evaluations - 1,
                "xtol": 1e-4,
                "ftol": 1e-5,
            },
        )
        optimizer_success = bool(result.success)

    if not np.isfinite(best["cost"]):
        raise ValueError("No fully photo-supported complete chart was found")

    refined = displaced_mesh(base, best["parameters"], config.control_hw, ink.shape)
    diagnostics = {
        "method": "fixed binary coding cost with bounded interior mesh optimization",
        "uses_learned_weights": False,
        "coding_axes": ["rows", "columns"],
        "initial_coding_cost": reference_cost,
        "final_objective": best["cost"],
        "objective_evaluations": evaluations[0],
        "optimizer_reported_success": optimizer_success,
        "initial_nonpositive_cell_corner_fraction": float(
            (base_determinants <= 0).mean()
        ),
        "best_history": history,
        "perimeter_fixed": True,
        "source_ink_mean": reference_mass,
        "mass_penalty_free_fraction": 0.05,
        "parameter_count": count,
        "source_cue_xy": refined[::4, ::4].reshape(-1, 2).tolist(),
    }
    return refined, diagnostics

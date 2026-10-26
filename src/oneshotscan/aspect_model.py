"""Model 2: learned proportions from a predicted boundary and calibration."""

from dataclasses import asdict, dataclass

import cv2
import numpy as np
import torch
from torch import nn


SCHEMA = "oneshotscan-calibrated-aspect-v1"
SIDE_SAMPLES = 8
FEATURE_COUNT = 4 * SIDE_SAMPLES * 2 + 4 * 2 + 1


def validate_intrinsics(intrinsics):
    matrix = np.asarray(intrinsics, dtype=np.float64)

    if (
        matrix.shape != (3, 3)
        or not np.isfinite(matrix).all()
        or min(matrix[0, 0], matrix[1, 1]) <= 0
        or not np.allclose(matrix[2], [0, 0, 1])
        or abs(np.linalg.det(matrix)) < 1e-9
    ):
        raise ValueError(
            "Intrinsics must be a finite pinhole 3x3 matrix in photo pixels"
        )

    return matrix


def sample_side(points):
    points = np.asarray(points, dtype=float)
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=-1))]

    if len(points) < 2 or distance[-1] <= 1e-9:
        raise ValueError("Aspect prediction needs four nondegenerate boundary sides")

    positions = np.linspace(0, distance[-1], SIDE_SAMPLES, endpoint=False)
    return np.stack(
        [np.interp(positions, distance, points[:, axis]) for axis in (0, 1)], axis=-1
    )


def boundary_samples(contour, corners):
    contour = np.asarray(contour, dtype=float)
    corners = np.asarray(corners, dtype=float)

    if contour.ndim != 2 or contour.shape[1] != 2 or corners.shape != (4, 2):
        raise ValueError(
            "Aspect prediction requires a contour and four ordered corners"
        )

    indices = np.linalg.norm(contour[:, None] - corners[None], axis=-1).argmin(axis=0)
    ordered = (indices - indices[0]) % len(contour)

    if not np.all(np.diff(ordered) > 0):
        contour = contour[::-1]
        indices = len(contour) - 1 - indices
        ordered = (indices - indices[0]) % len(contour)

    if not np.all(np.diff(ordered) > 0):
        raise ValueError("Boundary corner order is ambiguous")

    contour = np.roll(contour, -int(indices[0]), axis=0)
    contour = np.vstack((contour, contour[:1]))
    stops = [*ordered.tolist(), len(contour) - 1]
    sides = [
        contour[first : last + 1]
        for first, last in zip(stops[:-1], stops[1:], strict=True)
    ]
    return np.concatenate([sample_side(side) for side in sides])


def aspect_features(samples, intrinsics, *, profile="boundary"):
    """Calibrated planar reference and boundary-shape features for a learned model.

    OpenCV derives H = s*K*[r1, r2, t] for a metric planar parameterization.
    With unit-square coordinates on a W-by-H sheet the columns become W*r1
    and H*r2. FULL 3D column norms after K-inverse therefore have ratio W/H.
    Image-plane edge lengths would retain perspective foreshortening. The
    reference is approximate on a curved page; the model learns a residual.
    See docs.opencv.org/4.13.0/d9/dab/tutorial_homography.html.
    """
    matrix = validate_intrinsics(intrinsics)
    samples = np.asarray(samples, dtype=np.float64)

    if samples.shape != (4 * SIDE_SAMPLES, 2) or not np.isfinite(samples).all():
        raise ValueError("Aspect features need 32 finite boundary samples")

    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    corners = samples[::SIDE_SAMPLES].astype(np.float32)
    homography = cv2.getPerspectiveTransform(unit, corners)
    basis = np.linalg.solve(matrix, homography)
    width, height = np.linalg.norm(basis[:, 0]), np.linalg.norm(basis[:, 1])
    planar_ratio = float(np.clip(width / max(height, 1e-9), 0.15, 6))
    rays = np.c_[samples, np.ones(len(samples))] @ np.linalg.inv(matrix).T
    rays = rays[:, :2] / rays[:, 2:]
    scale = max(float(np.sqrt(np.mean((rays - rays.mean(0)) ** 2))), 1e-6)
    normalized = (rays - rays.mean(0)) / scale
    features = np.r_[
        normalized.ravel(), rays[::SIDE_SAMPLES].ravel(), np.log(planar_ratio)
    ]

    if features.shape != (FEATURE_COUNT,):
        raise ValueError(
            "Aspect feature dimensionality differs from its model contract"
        )

    if profile == "projective":
        # The added unit-square coordinates expose boundary departures from
        # the corner plane; normalized calibrated columns describe its pose.
        homogeneous = np.c_[samples, np.ones(len(samples))]
        unit_points = homogeneous @ np.linalg.inv(homography).T

        if np.any(np.abs(unit_points[:, 2]) < 1e-8):
            raise ValueError("The aspect boundary crosses the reference plane horizon")

        unit_points = unit_points[:, :2] / unit_points[:, 2:]
        pose = basis / np.maximum(np.linalg.norm(basis, axis=0), 1e-9)
        features = np.r_[features, unit_points.ravel(), pose.ravel()]
    elif profile != "boundary":
        raise ValueError("Aspect feature profile must be boundary or projective")

    if not np.isfinite(features).all():
        raise ValueError("Aspect features contain nonfinite calibrated coordinates")

    return features.astype(np.float32)


@dataclass(frozen=True)
class AspectConfig:
    profile: str = "boundary"
    width: int = 96

    def __post_init__(self):
        if self.profile not in {"boundary", "projective"}:
            raise ValueError("Aspect feature profile must be boundary or projective")

        if (
            not isinstance(self.width, int)
            or isinstance(self.width, bool)
            or self.width < 24
            or self.width > 384
            or self.width % 8
        ):
            raise ValueError("Aspect width must be a multiple of eight from 24 to 384")

    @property
    def feature_count(self):
        return FEATURE_COUNT + (
            4 * SIDE_SAMPLES * 2 + 9 if self.profile == "projective" else 0
        )

    def to_dict(self):
        return asdict(self)


class AspectNet(nn.Module):
    def __init__(self, config=AspectConfig()):
        super().__init__()
        self.config = config
        middle = 2 * config.width // 3
        self.layers = nn.Sequential(
            nn.Linear(config.feature_count, config.width),
            nn.ReLU(),
            nn.Linear(config.width, middle),
            nn.ReLU(),
            nn.Linear(middle, 1),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features):
        return features[:, FEATURE_COUNT - 1] + 0.7 * torch.tanh(
            self.layers(features).squeeze(-1)
        )


def load_aspect_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if checkpoint.get("schema") != SCHEMA:
        raise ValueError("Expected an oneshotscan calibrated aspect checkpoint")

    model = AspectNet(AspectConfig(**checkpoint.get("config", {})))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint["metadata"]


def predict_aspect(model, boundary, intrinsics):
    samples = boundary_samples(boundary["contour_xy"], boundary["corners_xy"])
    features = aspect_features(samples, intrinsics, profile=model.config.profile)
    tensor = torch.from_numpy(features)[None].to(next(model.parameters()).device)
    model.eval()

    with torch.no_grad():
        log_ratio = float(model(tensor).cpu()[0])

    ratio = float(np.exp(log_ratio))

    if not 0.2 <= ratio <= 5:
        raise ValueError("Predicted page proportions are outside the supported range")

    return {
        "width_over_height": ratio,
        "calibrated_planar_baseline": float(np.exp(features[FEATURE_COUNT - 1])),
        "physical_size_mm": None,
        "scope": "relative proportions under a learned paper-deformation prior",
    }

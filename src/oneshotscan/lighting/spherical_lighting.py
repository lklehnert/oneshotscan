"""Low-order diffuse lighting in a learned material-frame normal field."""

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.compact_grid import GridBlock, canonical_shape


SCHEMA = "oneshotscan-diffuse-sh-v1"
LIGHTING_HW = (128, 96)
BASIS_NAMES = ("Y00", "Y1y", "Y1z", "Y1x", "Y2xy", "Y2yz", "Y20", "Y2xz", "Y2xx-yy")


def real_sh_basis(normals):
    """Return nine orthonormal real SH basis values through degree two.

    Coefficients represent diffuse irradiance in the relative material frame.
    They are not an absolute environment-map measurement. Visibility-dependent
    cast shadows require the correction model's spatial residual.
    """
    if normals.ndim != 4 or normals.shape[1] != 3:
        raise ValueError("SH evaluation requires B3HW unit-normal fields")

    normals = F.normalize(normals, dim=1, eps=1e-8)
    x, y, z = normals[:, 0], normals[:, 1], normals[:, 2]
    return torch.stack(
        (
            torch.ones_like(x) * 0.2820947918,
            0.4886025119 * y,
            0.4886025119 * z,
            0.4886025119 * x,
            1.0925484306 * x * y,
            1.0925484306 * y * z,
            0.3153915653 * (3 * z * z - 1),
            1.0925484306 * x * z,
            0.5462742153 * (x * x - y * y),
        ),
        dim=1,
    )


def render_irradiance(coefficients, normals):
    if coefficients.ndim != 3 or coefficients.shape[1:] != (3, 9):
        raise ValueError("Diffuse SH coefficients must have shape Bx3x9")

    basis = real_sh_basis(normals)

    if coefficients.shape[0] != basis.shape[0]:
        raise ValueError("SH coefficients and geometry batch sizes must match")

    return torch.einsum("bck,bkhw->bchw", coefficients, basis)


def geometry_context(grid_prediction, output_hw):
    """Normals and image-grid derivatives; auxiliary shape has relative scale."""
    grid = np.asarray(grid_prediction["xy"], dtype=np.float32)
    shape = grid_prediction.get("shape_canonical")
    frame = "compact model's learned relative material frame"

    if shape is None:
        normalized = grid_prediction.get("shape_normalized")

        if normalized is None:
            raise ValueError(
                "SH conditioning requires predicted relative surface shape"
            )

        # The reference weights used per-axis training normalization. This UVDoc
        # scale conversion is an approximation for mixed-source pretrained output.
        shape = canonical_shape(
            np.asarray(normalized) * np.array([0.23984466, 0.24802974, 0.3904756])
        )
        frame = "UVDoc-normalized reference shape; mixed-source scale uncertainty"

    shape = np.asarray(shape, dtype=np.float32)

    if (
        shape.shape != (*grid.shape[:2], 3)
        or grid.ndim != 3
        or grid.shape[-1] != 2
        or not np.isfinite(grid).all()
        or not np.isfinite(shape).all()
        or min(output_hw) < 2
    ):
        raise ValueError(
            "Lighting geometry needs finite, aligned xy and relative-XYZ grids"
        )

    vertical, horizontal = np.gradient(shape, axis=(0, 1))
    normals = np.cross(horizontal, vertical)
    lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
    supported = lengths[..., 0] > 1e-9
    normals /= np.maximum(lengths, 1e-9)
    normals[~supported] = [0, 0, 1]

    if np.median(normals[..., 2]) < 0:
        normals *= -1

    dy, dx = np.gradient(grid, axis=(0, 1))
    scale = max(
        float(np.linalg.norm(dx, axis=-1).mean()),
        float(np.linalg.norm(dy, axis=-1).mean()),
        1e-6,
    )
    derivatives = np.concatenate((dx, dy), axis=-1) / scale
    features = np.concatenate((normals, derivatives, supported[..., None]), axis=-1)
    features = cv2.resize(features, output_hw[::-1], interpolation=cv2.INTER_LINEAR)
    norms = np.linalg.norm(features[..., :3], axis=-1, keepdims=True)
    features[..., :3] /= np.maximum(norms, 1e-8)
    return features.astype(np.float32), {
        "normal_frame": frame,
        "normal_supported_fraction": float(supported.mean()),
        "metric_3d_reconstruction": False,
        "physical_lighting_direction_identifiable": False,
    }


@dataclass(frozen=True)
class SHConfig:
    minimum_field: float = 0.005
    maximum_field: float = 1.5

    def __post_init__(self):
        if not 0 < self.minimum_field < 0.1 or not 1 <= self.maximum_field <= 4:
            raise ValueError("Diffuse-lighting bounds are invalid")


class SphericalLightingNet(nn.Module):
    """Model 4 predicts 27 diffuse irradiance coefficients from RGB and normals."""

    def __init__(self, config=SHConfig()):
        super().__init__()
        self.config = config
        self.encoder = nn.Sequential(
            nn.Conv2d(7, 16, 3, 2, 1),
            nn.ReLU6(),
            GridBlock(16, 24, 2),
            GridBlock(24, 48, 2),
            GridBlock(48, 64, 2),
            GridBlock(64, 64),
        )
        self.head = nn.Linear(64, 27)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.head.bias.data.reshape(3, 9)[:, 0] = 1.8

    def forward(self, image, normals, valid):
        if (
            image.ndim != 4
            or image.shape[1] != 3
            or normals.shape != image.shape
            or valid.shape != (image.shape[0], 1, *image.shape[2:])
        ):
            raise ValueError("Lighting prediction needs RGB, normals and B1HW validity")

        feature = torch.cat((image, normals, valid), dim=1)
        feature = F.interpolate(
            feature, LIGHTING_HW, mode="bilinear", align_corners=False
        )
        feature = self.encoder(feature).mean(dim=(2, 3))
        raw = self.head(feature).reshape(-1, 3, 9)
        dc = F.softplus(raw[:, :, :1])
        return torch.cat((dc, 1.5 * torch.tanh(raw[:, :, 1:])), dim=-1)

    def field(self, coefficients, normals):
        return render_irradiance(coefficients, normals).clamp(
            self.config.minimum_field, self.config.maximum_field
        )


def fit_reference_coefficients(field, normals, valid, *, ridge=0.02):
    """Training/reference preparation only; never called by scanner inference."""
    if field.shape != normals.shape or valid.shape != field.shape[:1] + field.shape[2:]:
        raise ValueError("SH reference fitting needs linear RGB, normals and BHW mask")

    basis = real_sh_basis(normals).flatten(2).transpose(1, 2)
    colors = field.flatten(2).transpose(1, 2)
    weight = valid.flatten(1).to(field.dtype)
    gram = basis.transpose(1, 2) @ (basis * weight[..., None])
    right = basis.transpose(1, 2) @ (colors * weight[..., None])
    eye = torch.eye(9, dtype=field.dtype, device=field.device)[None]
    regularization = ridge * weight.sum(dim=1).clamp_min(1)[:, None, None]
    coefficients = torch.linalg.solve(gram + eye * regularization, right).transpose(
        1, 2
    )
    return coefficients


def lighting_loss(model, coefficients, reference_coefficients, normals, target, valid):
    field = model.field(coefficients, normals)
    weight = valid[:, None].to(field.dtype)
    reference_field = render_irradiance(reference_coefficients, normals)
    denominator = (3 * weight.sum()).clamp_min(1)
    field_error = ((field - reference_field).abs() * weight).sum() / denominator
    coefficient_error = F.smooth_l1_loss(coefficients, reference_coefficients, beta=0.1)
    target_error = ((field - target).abs() * weight).sum() / denominator
    loss = field_error + 0.05 * coefficient_error + 0.1 * target_error
    return loss, {
        "diffuse_field_mae": float(field_error.detach()),
        "coefficient_loss": float(coefficient_error.detach()),
        "unmodelled_shading_mae": float(target_error.detach()),
    }


def save_sh_checkpoint(path, model, metadata):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "schema": SCHEMA,
            "config": asdict(model.config),
            "state_dict": model.state_dict(),
            "metadata": metadata,
        },
        temporary,
    )
    temporary.replace(path)


def load_sh_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if checkpoint.get("schema") != SCHEMA:
        raise ValueError("Expected an ordinary-photo SH illumination checkpoint")

    model = SphericalLightingNet(SHConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint["metadata"]

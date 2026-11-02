"""Independent RGB predictor for mapping-connection coefficients and affine gauge."""

from dataclasses import asdict, dataclass
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ConnectionRGBConfig:
    input_edge: int = 384
    grid_rows: int = 33
    grid_columns: int = 25
    mode: str = "connection"
    coefficient_scale: float = 4.0

    def __post_init__(self):
        if (
            type(self.input_edge) is not int
            or not 128 <= self.input_edge <= 768
            or self.input_edge % 128
            or any(
                type(value) is not int or not 5 <= value <= 89 for value in self.grid_hw
            )
            or self.mode not in ("connection", "coordinate-control")
            or type(self.coefficient_scale) not in (int, float)
            or not math.isfinite(self.coefficient_scale)
            or not 0 < self.coefficient_scale <= 16
        ):
            raise ValueError("Invalid mapping-connection RGB configuration")

    @property
    def grid_hw(self):
        return self.grid_rows, self.grid_columns


class ImageResidualBlock(nn.Module):
    def __init__(self, first, second):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(first, second, 3, stride=2, padding=1),
            nn.GroupNorm(8, second),
            nn.SiLU(),
            nn.Conv2d(second, second, 3, padding=1),
            nn.GroupNorm(8, second),
        )
        self.shortcut = nn.Conv2d(first, second, 1, stride=2)

    def forward(self, image):
        return F.silu(self.main(image) + self.shortcut(image))


class ConnectionRGB(nn.Module):
    """Predict a derivative-change field, three gauge anchors and log aspect.

    The matched coordinate arm is a training control with the same new image
    encoder. It is deliberately not labeled as another independent architecture.
    No prior scanner, source-coordinate map, segmentation or checkpoint is used.
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = config or ConnectionRGBConfig()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 7, stride=4, padding=3),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            ImageResidualBlock(32, 64),
            ImageResidualBlock(64, 128),
            ImageResidualBlock(128, 192),
        )
        self.latent = nn.Sequential(
            nn.Linear(192 * 4 * 4, 512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.SiLU(),
        )
        self.gauge = nn.Linear(512, 6)
        self.aspect = nn.Linear(512, 1)
        channels = 6 if self.config.mode == "connection" else 2
        self.geometry = nn.Linear(
            512, channels * self.config.grid_rows * self.config.grid_columns
        )
        nn.init.zeros_(self.geometry.weight)
        nn.init.zeros_(self.geometry.bias)
        nn.init.zeros_(self.gauge.weight)
        nominal = torch.tensor([[0.15, 0.15], [0.85, 0.15], [0.15, 0.85]])

        with torch.no_grad():
            self.gauge.bias.copy_(torch.logit(nominal).flatten())

        nn.init.zeros_(self.aspect.weight)
        nn.init.zeros_(self.aspect.bias)
        v, u = torch.meshgrid(
            torch.linspace(0, 1, self.config.grid_rows),
            torch.linspace(0, 1, self.config.grid_columns),
            indexing="ij",
        )
        self.register_buffer("nominal_chart", 0.15 + 0.7 * torch.stack((u, v), -1))

    def forward(self, image):
        if not torch.jit.is_tracing() and (
            image.ndim != 4
            or image.shape[1:] != (3, self.config.input_edge, self.config.input_edge)
        ):
            raise ValueError("The model needs a fixed-edge ordinary RGB tensor")

        features = self.features(2 * image - 1)
        pooled = F.avg_pool2d(features, kernel_size=self.config.input_edge // 128)
        latent = self.latent(pooled.flatten(1))
        anchors = torch.sigmoid(self.gauge(latent)).reshape(-1, 3, 2)
        log_aspect = self.aspect(latent)[:, 0]

        if self.config.mode == "connection":
            geometry = self.geometry(latent).reshape(-1, *self.config.grid_hw, 3, 2)
        else:
            geometry = self.geometry(latent).reshape(-1, *self.config.grid_hw, 2)
            geometry = geometry + self.nominal_chart

        return geometry, anchors, log_aspect

    def describe(self):
        return {
            "method": "RGB affine-invariant mapping-connection regression",
            "configuration": asdict(self.config),
            "input_contract": ["ordinary unmarked RGB photograph"],
            "learned_geometry": self.config.mode,
            "source_affine_gauge_points": 3,
            "uses_frozen_coarse_model": False,
            "uses_supplied_geometry_at_inference": False,
            "uses_supplied_camera_intrinsics": False,
            "uses_supplied_page_dimensions": False,
            "generates_document_rgb": False,
        }


def initial_feature_hash(model):
    digest = hashlib.sha256()

    for name, tensor in model.state_dict().items():
        if name.startswith(("features.", "latent.")):
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())

    return digest.hexdigest()


def save_connection_rgb(path, model):
    torch.save(
        {
            "schema": "oneshotscan-mapping-connection-rgb-v1",
            "configuration": asdict(model.config),
            "state_dict": model.state_dict(),
        },
        path,
    )


def load_connection_rgb(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)

    if payload.get("schema") != "oneshotscan-mapping-connection-rgb-v1":
        raise ValueError("Unsupported mapping-connection checkpoint")

    model = ConnectionRGB(ConnectionRGBConfig(**payload["configuration"]))
    model.load_state_dict(payload["state_dict"], strict=True)
    return model

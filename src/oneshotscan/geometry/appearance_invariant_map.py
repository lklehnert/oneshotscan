"""Fresh spatial-mixing CNN shared by counterfactual-training experiment arms."""

from dataclasses import asdict, dataclass
import hashlib

import torch
from torch import nn


@dataclass(frozen=True)
class AppearanceMapConfig:
    input_edge: int = 640
    grid_rows: int = 89
    grid_cols: int = 61
    base_channels: int = 32

    def __post_init__(self):
        sizes = (self.input_edge, self.grid_rows, self.grid_cols, self.base_channels)

        if (
            any(type(size) is not int for size in sizes)
            or self.input_edge % 32
            or not 128 <= self.input_edge <= 1024
            or any(
                size < 9 or size > 129 or size % 4 != 1
                for size in (self.grid_rows, self.grid_cols)
            )
            or self.base_channels not in (16, 24, 32, 48)
        ):
            raise ValueError("Invalid appearance-invariance map dimensions")

    @property
    def grid_hw(self):
        return self.grid_rows, self.grid_cols


class ResidualImageBlock(nn.Module):
    def __init__(self, first, second, *, stride=1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(first, second, 3, stride=stride, padding=1),
            nn.GroupNorm(8, second),
            nn.SiLU(),
            nn.Conv2d(second, second, 3, padding=1),
            nn.GroupNorm(8, second),
        )
        self.shortcut = (
            nn.Identity()
            if first == second and stride == 1
            else nn.Conv2d(first, second, 1, stride=stride)
        )
        self.activation = nn.SiLU()

    def forward(self, image):
        return self.activation(self.features(image) + self.shortcut(image))


class AppearanceInvariantMap(nn.Module):
    """Predict a complete material-to-source chart and aspect from RGB alone.

    All treatment/control arms use this same architecture and initial weights.
    The experiment tests appearance interventions and consistency supervision;
    it does not label those arms as independent architectures.
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = config or AppearanceMapConfig()
        base = self.config.base_channels
        channels = (base, base * 2, base * 4, base * 6)
        self.encoder = nn.Sequential(
            nn.PixelUnshuffle(4),
            ResidualImageBlock(48, channels[0]),
            *(
                ResidualImageBlock(first, second, stride=2)
                for first, second in zip(channels[:-1], channels[1:])
            ),
        )
        spatial_count = (self.config.input_edge // 32) ** 2
        coarse_hw = tuple((size - 1) // 4 + 1 for size in self.config.grid_hw)
        self.coarse_hw = coarse_hw
        self.spatial_mix = nn.Sequential(
            nn.Linear(spatial_count, spatial_count * 2),
            nn.GELU(),
            nn.Linear(spatial_count * 2, coarse_hw[0] * coarse_hw[1]),
        )
        self.material_features = nn.Sequential(
            ResidualImageBlock(channels[-1], channels[-1]),
            nn.ConvTranspose2d(channels[-1], base, 5, stride=4, padding=2),
            nn.SiLU(),
            ResidualImageBlock(base, base),
        )
        self.coordinate_head = nn.Conv2d(base, 2, 3, padding=1)
        self.aspect_head = nn.Sequential(
            nn.Linear(channels[-1], channels[-1]),
            nn.SiLU(),
            nn.Linear(channels[-1], 1),
        )
        nn.init.zeros_(self.coordinate_head.weight)
        nn.init.zeros_(self.coordinate_head.bias)
        nn.init.zeros_(self.aspect_head[-1].weight)
        nn.init.zeros_(self.aspect_head[-1].bias)
        v, u = torch.meshgrid(
            torch.linspace(0, 1, self.config.grid_rows),
            torch.linspace(0, 1, self.config.grid_cols),
            indexing="ij",
        )
        self.register_buffer("reference_chart", 0.15 + 0.7 * torch.stack((u, v))[None])

    def forward(self, image):
        edge = self.config.input_edge

        if image.ndim != 4 or image.shape[1:] != (3, edge, edge):
            raise ValueError(
                "Appearance-invariance maps receive RGB analysis frames only"
            )

        encoded = self.encoder(image)
        material = self.spatial_mix(encoded.flatten(2))
        material = material.reshape(image.shape[0], encoded.shape[1], *self.coarse_hw)
        offsets = self.coordinate_head(self.material_features(material)).tanh() * 0.75
        log_aspect = self.aspect_head(encoded.mean(dim=(-1, -2))).squeeze(-1)
        return self.reference_chart + offsets, log_aspect


def state_fingerprint(model):
    digest = hashlib.sha256()

    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())

    return digest.hexdigest()


def load_appearance_map(path, *, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)

    if payload.get("schema") != "oneshotscan-appearance-invariance-v1":
        raise ValueError("Unsupported appearance-invariance checkpoint")

    model = AppearanceInvariantMap(AppearanceMapConfig(**payload["configuration"]))
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device).eval()
    return model, payload["identity"]


def appearance_checkpoint(model, identity, **training_state):
    return {
        "schema": "oneshotscan-appearance-invariance-v1",
        "configuration": asdict(model.config),
        "identity": identity,
        "state_dict": model.state_dict(),
        **training_state,
    }

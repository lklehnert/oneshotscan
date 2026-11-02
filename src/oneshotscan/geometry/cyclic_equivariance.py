"""C4-equivariant image reasoning with vector-valued map and aspect readouts.

Quarter-turn symmetry is enforced in every learned convolution. The conventional
control has the same spatial stages and approximately matched parameter count.
Neither arm loads an existing mapper or changes the source-pixel output contract.
"""

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class CyclicConfig:
    input_edge: int = 257
    grid_edge: int = 33
    mode: str = "cyclic"

    def __post_init__(self):
        if (
            self.input_edge not in (65, 129, 257, 513)
            or type(self.input_edge) is not int
            or type(self.grid_edge) is not int
            or not 9 <= self.grid_edge <= 89
            or self.grid_edge % 2 != 1
            or self.mode not in ("cyclic", "conventional-control")
        ):
            raise ValueError("Unsupported cyclic-network configuration")


def rotate_regular(features, turns):
    """Act on orientation channels and the spatial lattice together."""
    return torch.rot90(torch.roll(features, turns, dims=1), turns, dims=(-2, -1))


def rotate_mapping(mapping, turns):
    """Conjugate a unit-square backward map by an image quarter turn."""
    rotated = torch.rot90(mapping, turns, dims=(-3, -2)) - 0.5
    x, y = rotated.unbind(dim=-1)
    components = ((x, y), (y, -x), (-x, -y), (-y, x))[turns % 4]
    return torch.stack(components, dim=-1) + 0.5


class CyclicLift(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size=7, stride=2):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(output_channels, input_channels, kernel_size, kernel_size)
        )
        self.bias = nn.Parameter(torch.zeros(output_channels))
        self.stride = stride
        self.padding = kernel_size // 2
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, image):
        return torch.stack(
            [
                F.conv2d(
                    image,
                    torch.rot90(self.weight, turn, dims=(-2, -1)),
                    self.bias,
                    stride=self.stride,
                    padding=self.padding,
                )
                for turn in range(4)
            ],
            dim=1,
        )


class CyclicConv(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size=3, stride=1):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(output_channels, 4 * input_channels, kernel_size, kernel_size)
        )
        self.bias = nn.Parameter(torch.zeros(output_channels))
        self.stride = stride
        self.padding = kernel_size // 2
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, features):
        if features.ndim != 5 or features.shape[1] != 4:
            raise ValueError("Cyclic convolution requires four orientation fields")

        outputs = []

        for turn in range(4):
            aligned = torch.roll(features, -turn, dims=1).flatten(1, 2)
            kernel = torch.rot90(self.weight, turn, dims=(-2, -1))
            outputs.append(
                F.conv2d(
                    aligned,
                    kernel,
                    self.bias,
                    stride=self.stride,
                    padding=self.padding,
                )
            )

        return torch.stack(outputs, dim=1)


class OrientationNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.normalization = nn.GroupNorm(math.gcd(channels, 8), channels)

    def forward(self, features):
        batch, orientations, channels, height, width = features.shape
        normalized = self.normalization(
            features.reshape(batch * orientations, channels, height, width)
        )
        return normalized.reshape(batch, orientations, channels, height, width)


class SquareResize(nn.Module):
    """Use a fixed, symmetric interpolation matrix and deterministic matmuls."""

    def __init__(self, input_edge, output_edge):
        super().__init__()
        coordinates = torch.linspace(
            0, input_edge - 1, output_edge, dtype=torch.float64
        )
        left = coordinates.floor().long()
        right = (left + 1).clamp(max=input_edge - 1)
        fraction = coordinates - left
        matrix = torch.zeros(output_edge, input_edge, dtype=torch.float64)
        rows = torch.arange(output_edge)
        matrix[rows, left] += 1 - fraction
        matrix[rows, right] += fraction
        matrix = (matrix + matrix.flip((0, 1))) / 2
        self.register_buffer("matrix", matrix.float())

    def forward(self, values):
        if values.shape[-2:] != (self.matrix.shape[1], self.matrix.shape[1]):
            raise ValueError("Square interpolation received an unexpected lattice")

        return torch.matmul(self.matrix, torch.matmul(values, self.matrix.T))


def feature_block(input_channels, output_channels, *, cyclic, stride=1, kernel=3):
    if cyclic:
        convolution = CyclicConv(input_channels, output_channels, kernel, stride)
        normalization = OrientationNorm(output_channels)
    else:
        convolution = nn.Conv2d(
            input_channels,
            output_channels,
            kernel,
            stride=stride,
            padding=kernel // 2,
        )
        normalization = nn.GroupNorm(math.gcd(output_channels, 8), output_channels)

    return nn.Sequential(convolution, normalization, nn.SiLU())


class CyclicPageMap(nn.Module):
    """Predict geometry with an enforced C4 field action, or its conventional control."""

    def __init__(self, config=None):
        super().__init__()
        self.config = config or CyclicConfig()
        cyclic = self.config.mode == "cyclic"
        self.cyclic = cyclic
        multiplier = 1 if cyclic else 2
        widths = [multiplier * value for value in (8, 16, 24, 32, 48, 64)]

        if cyclic:
            self.lift = nn.Sequential(
                CyclicLift(3, widths[0]), OrientationNorm(widths[0]), nn.SiLU()
            )
        else:
            self.lift = nn.Sequential(
                nn.Conv2d(3, widths[0], 7, stride=2, padding=3),
                nn.GroupNorm(8, widths[0]),
                nn.SiLU(),
            )

        self.down = nn.ModuleList(
            [
                feature_block(first, second, cyclic=cyclic, stride=2)
                for first, second in zip(widths[:-1], widths[1:])
            ]
        )
        final_edge = (self.config.input_edge - 1) // 64 + 1
        local_edge = (self.config.input_edge - 1) // 16 + 1
        self.to_context = SquareResize(final_edge, 9)
        self.context = nn.Sequential(
            feature_block(widths[-1], widths[-1], cyclic=cyclic, kernel=9),
            feature_block(widths[-1], widths[-1], cyclic=cyclic),
        )
        self.context_resize = SquareResize(9, self.config.grid_edge)
        self.local_resize = SquareResize(local_edge, self.config.grid_edge)
        self.decoder = nn.Sequential(
            feature_block(widths[3] + widths[-1], widths[3], cyclic=cyclic),
            feature_block(widths[3], widths[3], cyclic=cyclic),
        )
        self.geometry = nn.Conv2d(widths[3], 2, 1, bias=not cyclic)
        self.aspect = nn.Linear(widths[-1], 1, bias=not cyclic)
        nn.init.normal_(self.geometry.weight, std=1e-3)
        nn.init.normal_(self.aspect.weight, std=1e-3)

        if not cyclic:
            nn.init.zeros_(self.geometry.bias)
            nn.init.zeros_(self.aspect.bias)

        axis = torch.arange(self.config.grid_edge, dtype=torch.float64)
        axis = (axis - (self.config.grid_edge - 1) / 2) * (
            0.7 / (self.config.grid_edge - 1)
        )
        v, u = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("nominal_centered", torch.stack((u, v), dim=-1).float())

    def forward(self, image):
        if image.ndim != 4 or image.shape[1:] != (
            3,
            self.config.input_edge,
            self.config.input_edge,
        ):
            raise ValueError("The cyclic model requires its fixed square RGB frame")

        features = self.lift(2 * image - 1)
        local = None

        for index, block in enumerate(self.down):
            features = block(features)

            if index == 2:
                local = features

        context = self.context(self.to_context(features))
        channel_axis = 2 if self.cyclic else 1
        decoded = self.decoder(
            torch.cat(
                (self.local_resize(local), self.context_resize(context)),
                dim=channel_axis,
            )
        )

        if self.cyclic:
            batch, orientations, channels, height, width = decoded.shape
            coefficients = self.geometry(
                decoded.reshape(batch * orientations, channels, height, width)
            ).reshape(batch, orientations, 2, height, width)
            vectors = []

            for turn in range(4):
                x, y = coefficients[:, turn].unbind(dim=1)
                components = ((x, y), (y, -x), (-x, -y), (-y, x))[turn]
                vectors.append(torch.stack(components, dim=1))

            displacement = torch.stack(vectors).mean(dim=0)
            pooled = context.mean(dim=(-2, -1))
            oriented_aspect = self.aspect(pooled)[..., 0]
            signs = oriented_aspect.new_tensor([1, -1, 1, -1])
            log_aspect = (oriented_aspect * signs).mean(dim=1)
        else:
            displacement = self.geometry(decoded)
            log_aspect = self.aspect(context.mean(dim=(-2, -1)))[:, 0]

        mapping = (
            0.5 + self.nominal_centered + 0.5 * displacement.tanh().permute(0, 2, 3, 1)
        )
        return mapping, log_aspect

    def describe(self):
        return {
            "method": "C4-equivariant global image reasoning",
            "configuration": asdict(self.config),
            "exact_quarter_turn_field_action": self.cyclic,
            "rotation_scope": "square analysis lattice; floating-point tolerance",
            "uses_frozen_coarse_model": False,
            "input_contract": ["ordinary unmarked RGB photograph"],
            "generates_document_rgb": False,
        }


def cyclic_objective(
    prediction, target_mapping, target_log_aspect, *, coordinate_scale=639
):
    if not math.isfinite(coordinate_scale) or coordinate_scale <= 0:
        raise ValueError("Coordinate scale must be finite and positive")

    mapping, log_aspect = prediction

    if mapping.shape != target_mapping.shape or mapping.ndim != 4:
        raise ValueError("The cyclic objective needs paired batched mapping grids")

    alternatives, points, aspects = [], [], []

    for turns in range(4):
        target = torch.rot90(target_mapping, turns, dims=(1, 2))
        point_error = torch.linalg.vector_norm(
            (mapping - target) * coordinate_scale, dim=-1
        ).mean(dim=(1, 2))
        aspect_error = (log_aspect - (-1) ** turns * target_log_aspect).abs()
        alternatives.append(point_error + aspect_error)
        points.append(point_error)
        aspects.append(aspect_error)

    candidates = torch.stack(alternatives)
    loss, chosen = candidates.min(dim=0)
    selected_points = torch.stack(points).gather(0, chosen[None])[0]
    selected_aspects = torch.stack(aspects).gather(0, chosen[None])[0]
    return loss.mean(), {
        "mapping_analysis640_px": selected_points.mean(),
        "absolute_log_aspect": selected_aspects.mean(),
    }


def save_cyclic_model(path, model):
    torch.save(
        {
            "schema": "oneshotscan-cyclic-page-map-v1",
            "configuration": asdict(model.config),
            "state_dict": model.state_dict(),
        },
        path,
    )


def load_cyclic_model(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)

    if payload.get("schema") != "oneshotscan-cyclic-page-map-v1":
        raise ValueError("Unknown cyclic page-map checkpoint schema")

    model = CyclicPageMap(CyclicConfig(**payload["configuration"]))
    model.load_state_dict(payload["state_dict"], strict=True)
    return model

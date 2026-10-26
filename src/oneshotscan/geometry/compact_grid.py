"""Compact model 3: residual page coordinates after a classical corner warp."""

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.resample import as_float_image


SCHEMA = "oneshotscan-compact-rgb-grid-v1"
INPUT_SIZE = 256
GRID_HW = (45, 31)


def validate_input_size(input_size):
    if (
        not isinstance(input_size, int)
        or isinstance(input_size, bool)
        or input_size < 128
        or input_size > 512
        or input_size % 16
    ):
        raise ValueError("Grid input size must be a multiple of 16 from 128 to 512")


@dataclass(frozen=True)
class CompactGridConfig:
    width: int = 24
    detail: bool = False
    input_size: int = INPUT_SIZE
    global_context: bool = False
    grid_rows: int = GRID_HW[0]
    grid_cols: int = GRID_HW[1]

    def __post_init__(self):
        validate_input_size(self.input_size)

        for dimension in (self.grid_rows, self.grid_cols):
            if (
                not isinstance(dimension, int)
                or isinstance(dimension, bool)
                or not 3 <= dimension <= 257
            ):
                raise ValueError("Grid dimensions must be integers from 3 through 257")

        if (
            not isinstance(self.width, int)
            or isinstance(self.width, bool)
            or self.width < 8
            or self.width > 96
            or self.width % 8
        ):
            raise ValueError("Grid width must be a multiple of eight from 8 through 96")

        if not isinstance(self.detail, bool):
            raise ValueError("Grid detail must be a boolean")

        if not isinstance(self.global_context, bool):
            raise ValueError("Global context must be a boolean")

        if self.global_context and self.input_size % 64:
            raise ValueError("Global context needs an input size divisible by 64")

    @property
    def grid_hw(self):
        return self.grid_rows, self.grid_cols

    def to_dict(self):
        return asdict(self)


class GridBlock(nn.Module):
    def __init__(self, source, destination, stride=1, dilation=1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(
                source,
                source,
                3,
                stride,
                dilation,
                dilation=dilation,
                groups=source,
                bias=False,
            ),
            nn.BatchNorm2d(source),
            nn.ReLU6(),
            nn.Conv2d(source, destination, 1, bias=False),
            nn.BatchNorm2d(destination),
            nn.ReLU6(),
        )

    def forward(self, image):
        return self.layers(image)


class GlobalGridHead(nn.Module):
    """Connect all 4 x 4 page regions to a coarse residual lattice."""

    def __init__(self, channels, input_size, grid_hw=GRID_HW):
        super().__init__()
        # The stride-16 context is exactly partitioned into 4 x 4 bins.
        # Fixed pooling also permits deterministic CUDA backward execution.
        self.grid_hw = tuple(grid_hw)
        self.pool = nn.AvgPool2d(input_size // 64)
        self.hidden = nn.Linear(channels * 16, 128)
        self.activation = nn.ReLU6()
        self.output = nn.Linear(128, 5 * 9 * 7)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, feature):
        pooled = self.pool(feature).flatten(1)
        residual = self.output(self.activation(self.hidden(pooled)))
        lattice = residual.reshape(-1, 5, 9, 7)
        return F.interpolate(
            lattice, size=self.grid_hw, mode="bilinear", align_corners=True
        )


class CompactGridNet(nn.Module):
    def __init__(self, config=CompactGridConfig()):
        super().__init__()
        self.config = config
        width = config.width
        stem_width = max(8, 2 * width // 3)
        fine_width, context_width = 2 * width, 4 * width
        decoder_width = max(8, 8 * width // 3)
        self.stem = nn.Sequential(
            nn.Conv2d(4, stem_width, 3, 2, 1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.ReLU6(),
        )
        self.encoder = nn.ModuleList(
            [
                GridBlock(stem_width, width, 2),
                GridBlock(width, fine_width, 2),
                GridBlock(fine_width, context_width, 2),
            ]
        )
        dilations = (1, 2, 4, 8) if config.detail else (1, 1, 1, 1)
        self.context = nn.Sequential(
            *[
                GridBlock(context_width, context_width, dilation=dilation)
                for dilation in dilations
            ]
        )
        fusion_channels = context_width + (width + 2 if config.detail else fine_width)
        self.fusion = GridBlock(fusion_channels, decoder_width)
        self.refine = nn.Sequential(
            GridBlock(decoder_width, decoder_width),
            GridBlock(decoder_width, decoder_width),
        )
        self.xy_head = nn.Conv2d(decoder_width, 2, 1)
        self.shape_head = nn.Conv2d(decoder_width, 3, 1)
        row, column = torch.meshgrid(
            torch.linspace(0, 1, config.grid_rows),
            torch.linspace(0, 1, config.grid_cols),
            indexing="ij",
        )
        self.register_buffer(
            "nominal", torch.stack((column, row))[None], persistent=False
        )
        side = config.input_size // 4
        detail_y, detail_x = torch.meshgrid(
            torch.linspace(-1, 1, side), torch.linspace(-1, 1, side), indexing="ij"
        )
        self.register_buffer(
            "detail_coordinates",
            torch.stack((detail_x, detail_y))[None],
            persistent=False,
        )
        nn.init.zeros_(self.xy_head.weight)
        nn.init.zeros_(self.xy_head.bias)
        nn.init.zeros_(self.shape_head.weight)
        nn.init.zeros_(self.shape_head.bias)
        self.global_head = (
            GlobalGridHead(context_width, config.input_size, config.grid_hw)
            if config.global_context
            else None
        )

    def forward(self, image):
        if not torch.jit.is_tracing():
            expected = (4, self.config.input_size, self.config.input_size)

            if image.ndim != 4 or tuple(image.shape[1:]) != expected:
                raise ValueError(
                    "Grid input must be NCHW RGB plus mask at its configured size"
                )

        feature = self.stem(image)
        shallow = self.encoder[0](feature)
        middle = self.encoder[1](shallow)
        feature = self.context(self.encoder[2](middle))
        global_residual = (
            self.global_head(feature) if self.global_head is not None else None
        )
        fine = shallow if self.config.detail else middle
        feature = F.interpolate(
            feature, size=fine.shape[-2:], mode="bilinear", align_corners=False
        )
        features = [feature, fine]

        if self.config.detail:
            features.append(self.detail_coordinates.expand(image.shape[0], -1, -1, -1))

        feature = self.refine(self.fusion(torch.cat(features, dim=1)))
        feature = F.interpolate(
            feature, size=self.config.grid_hw, mode="bilinear", align_corners=True
        )
        xy_logits = self.xy_head(feature)
        shape = self.shape_head(feature)

        if global_residual is not None:
            xy_logits = xy_logits + global_residual[:, :2]
            shape = shape + global_residual[:, 2:]

        xy = self.nominal + 0.35 * torch.tanh(xy_logits)
        return xy, shape


def transform_points(points, homography):
    points = np.asarray(points)
    homogeneous = np.concatenate((points, np.ones((*points.shape[:-1], 1))), axis=-1)
    mapped = homogeneous @ homography.T

    if np.any(abs(mapped[..., 2]) < 1e-9):
        raise ValueError("Corner homography sends page points to infinity")

    return mapped[..., :2] / mapped[..., 2:]


def prepare_page(photo, boundary, *, input_size=INPUT_SIZE):
    validate_input_size(input_size)
    photo = as_float_image(photo)
    corners = np.asarray(boundary["corners_xy"], dtype=np.float32)
    mask = np.asarray(boundary["mask"])

    if (
        photo.ndim != 3
        or photo.shape[-1] != 3
        or corners.shape != (4, 2)
        or not np.isfinite(corners).all()
        or mask.shape != photo.shape[:2]
        or not cv2.isContourConvex(corners.reshape(4, 1, 2))
        or abs(cv2.contourArea(corners)) < 16
    ):
        raise ValueError(
            "Compact grid inference needs a nondegenerate RGB page boundary"
        )

    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    page_to_photo = cv2.getPerspectiveTransform(unit, corners)
    photo_to_pixels = np.diag([input_size - 1, input_size - 1, 1]) @ np.linalg.inv(
        page_to_photo
    )
    prepared = cv2.warpPerspective(
        photo,
        photo_to_pixels,
        (input_size, input_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    prepared_mask = cv2.warpPerspective(
        mask.astype(np.float32),
        photo_to_pixels,
        (input_size, input_size),
        flags=cv2.INTER_LINEAR,
    )
    tensor = np.concatenate((prepared, prepared_mask[..., None]), axis=-1)
    return tensor.astype(np.float32), page_to_photo


def load_compact_grid(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if checkpoint.get("schema") != SCHEMA:
        raise ValueError("Expected a compact ordinary-RGB grid checkpoint")

    model = CompactGridNet(CompactGridConfig(**checkpoint.get("config", {})))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint["metadata"]


class CompactGridPredictor:
    def __init__(self, checkpoint, *, device="cpu"):
        import hashlib

        self.model, self.metadata = load_compact_grid(checkpoint)
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.checkpoint_sha256 = hashlib.sha256(
            Path(checkpoint).read_bytes()
        ).hexdigest()

    def predict(self, photo, boundary, aspect_ratio):
        if not np.isfinite(aspect_ratio) or aspect_ratio <= 0:
            raise ValueError("Grid prediction needs a positive page ratio")

        prepared, homography = prepare_page(
            photo, boundary, input_size=self.model.config.input_size
        )
        tensor = torch.from_numpy(prepared.transpose(2, 0, 1).copy())[None].to(
            self.device
        )

        with torch.no_grad():
            xy, shape = self.model(tensor)

        nominal = xy[0].cpu().numpy().transpose(1, 2, 0)
        geometry = shape[0].cpu().numpy().transpose(1, 2, 0)
        native = transform_points(nominal, homography)

        if not np.isfinite(native).all() or not np.isfinite(geometry).all():
            raise ValueError("Compact grid prediction returned nonfinite geometry")

        return {
            "xy": native,
            "shape_canonical": geometry,
            "checkpoint_sha256": self.checkpoint_sha256,
            "source": "compact ordinary-RGB residual grid",
            "inference_inputs": ["ordinary RGB", "predicted RGB page boundary"],
            "shape_frame": "learned material axes; relative scale; not camera XYZ",
        }


def canonical_shape(xyz):
    xyz = np.asarray(xyz, dtype=float)
    horizontal = np.diff(xyz, axis=1).mean(axis=(0, 1))
    horizontal /= max(np.linalg.norm(horizontal), 1e-9)
    vertical = np.diff(xyz, axis=0).mean(axis=(0, 1))
    vertical -= horizontal * np.dot(vertical, horizontal)
    vertical /= max(np.linalg.norm(vertical), 1e-9)
    normal = np.cross(horizontal, vertical)
    local = (xyz - xyz.mean(axis=(0, 1))) @ np.stack(
        (horizontal, vertical, normal), axis=1
    )
    width = np.median(np.linalg.norm(np.diff(local, axis=1), axis=-1).sum(axis=1))
    height = np.median(np.linalg.norm(np.diff(local, axis=0), axis=-1).sum(axis=0))
    return (local / max(width, height, 1e-9)).astype(np.float32)


def compact_grid_loss(prediction, target_xy, target_shape):
    xy, shape = prediction

    if xy.shape != target_xy.shape or shape.shape != target_shape.shape:
        raise ValueError(
            "Compact grid labels must match the predicted xy/shape tensors"
        )

    position = F.smooth_l1_loss(xy, target_xy, beta=0.02)
    geometry = F.smooth_l1_loss(shape, target_shape, beta=0.02)
    increments = xy.sum() * 0

    for axis in (2, 3):
        increments = increments + F.l1_loss(
            torch.diff(xy, dim=axis), torch.diff(target_xy, dim=axis)
        )

    total = position + 0.5 * increments + 0.2 * geometry
    return total, {
        "position": float(position.detach()),
        "increments": float(increments.detach()),
        "shape": float(geometry.detach()),
    }

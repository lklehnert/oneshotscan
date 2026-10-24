"""Compact fully convolutional indexed heatmaps with subpixel and graph heads."""

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor, nn

from flatscan.grid import GridSpec, resize_points
from flatscan.resample import as_float_image


@dataclass(frozen=True)
class DetectorConfig:
    rows: int = 9
    cols: int = 7
    image_size: int = 512
    feature_channels: int = 48
    context_dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    use_offsets: bool = True
    use_topology: bool = True
    confidence_temperature: float = 1.0
    confidence_bias: float = 0.0

    def __post_init__(self) -> None:
        GridSpec(self.rows, self.cols)

        if self.image_size < 32 or self.image_size % 8:
            raise ValueError(
                "Detector input size must be a multiple of eight, at least 32"
            )

        if self.feature_channels < 8 or not self.context_dilations:
            raise ValueError("Feature width and context blocks must be positive")

        if any(dilation < 1 for dilation in self.context_dilations):
            raise ValueError("Context dilations must be positive")

        if self.confidence_temperature <= 0.0:
            raise ValueError("Confidence temperature must be positive")

    @property
    def spec(self) -> GridSpec:
        return GridSpec(self.rows, self.cols)

    @property
    def head_size(self) -> int:
        return self.image_size // 8

    def to_dict(self) -> dict:
        return asdict(self)


class ConvNorm(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        *,
        kernel: int = 3,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            input_channels,
            output_channels,
            kernel,
            stride=stride,
            padding=dilation * (kernel // 2),
            dilation=dilation,
            groups=groups,
            bias=False,
        )
        self.norm = nn.BatchNorm2d(output_channels)
        self.activation = nn.ReLU6()

    def forward(self, inputs: Tensor) -> Tensor:
        return self.activation(self.norm(self.conv(inputs)))


class SeparableBlock(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        *,
        stride: int = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.depthwise = ConvNorm(
            input_channels,
            input_channels,
            stride=stride,
            dilation=dilation,
            groups=input_channels,
        )
        self.pointwise = ConvNorm(input_channels, output_channels, kernel=1)
        self.residual = stride == 1 and input_channels == output_channels

    def forward(self, inputs: Tensor) -> Tensor:
        result = self.pointwise(self.depthwise(inputs))

        if self.residual:
            result = torch.clamp(result + inputs, 0.0, 6.0)

        return result


class TinyGridDetector(nn.Module):
    def __init__(self, config: DetectorConfig = DetectorConfig()) -> None:
        super().__init__()
        self.config = config
        channels = config.feature_channels
        count = config.spec.count
        self.stem = ConvNorm(3, 16, stride=2)
        self.downsample = nn.ModuleList(
            [SeparableBlock(16, 24, stride=2), SeparableBlock(24, channels, stride=2)]
        )
        self.context = nn.ModuleList(
            [
                SeparableBlock(channels, channels, dilation=d)
                for d in config.context_dilations
            ]
        )
        self.fusion = ConvNorm(channels + 2, channels, kernel=1)
        self.heatmap_head = nn.Conv2d(channels, count, 1)
        self.offset_head = (
            nn.Conv2d(channels, 2 * count, 1) if config.use_offsets else None
        )
        self.confidence_head = nn.Linear(channels, count)
        self.topology_head = (
            nn.Linear(channels, 4 * count) if config.use_topology else None
        )
        self.register_buffer(
            "coordinates", self._coordinate_channels(), persistent=False
        )
        nn.init.constant_(self.heatmap_head.bias, -2.19)

        if self.offset_head is not None:
            nn.init.zeros_(self.offset_head.weight)
            nn.init.zeros_(self.offset_head.bias)

    def _coordinate_channels(self) -> Tensor:
        size = self.config.head_size
        row, column = torch.meshgrid(
            torch.linspace(-1.0, 1.0, size),
            torch.linspace(-1.0, 1.0, size),
            indexing="ij",
        )
        return torch.stack((column, row), dim=0).unsqueeze(0)

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if not torch.jit.is_tracing():
            if image.ndim != 4 or image.shape[1:] != (
                3,
                self.config.image_size,
                self.config.image_size,
            ):
                raise ValueError("Input must be NCHW RGB at the configured input size")

        feature = self.stem(image)

        for block in self.downsample:
            feature = block(feature)

        for block in self.context:
            feature = block(feature)

        coordinate_channels = self.coordinates.expand(image.shape[0], -1, -1, -1)
        feature = self.fusion(torch.cat((feature, coordinate_channels), dim=1))
        heatmap = self.heatmap_head(feature)
        pooled = torch.mean(feature, dim=(2, 3))
        confidence = self.confidence_head(pooled)
        confidence = (
            confidence / self.config.confidence_temperature
            + self.config.confidence_bias
        )

        if self.offset_head is None:
            offsets = torch.repeat_interleave(heatmap, 2, dim=1) * 0.0
        else:
            offsets = 0.5 * torch.tanh(self.offset_head(feature))

        if self.topology_head is None:
            neighbors = (
                pooled[:, :1].unsqueeze(-1).expand(-1, self.config.spec.count, 4) * 0.0
            )
        else:
            neighbors = self.topology_head(pooled).reshape(
                -1, self.config.spec.count, 4
            )

        return heatmap, offsets, confidence, neighbors


def decode_torch(
    output: tuple[Tensor, Tensor, Tensor, Tensor],
    config: DetectorConfig,
) -> dict[str, Tensor]:
    heatmap, offsets, confidence_logits, neighbors = output
    batch, count, height, width = heatmap.shape
    flat = heatmap.reshape(batch, count, -1)
    peak_logits, flat_index = torch.max(flat, dim=-1)
    row = torch.div(flat_index, width, rounding_mode="floor")
    column = flat_index % width
    offset_field = offsets.reshape(batch, count, 2, height * width)
    gather_index = flat_index[:, :, None, None].expand(-1, -1, 2, 1)
    offset = torch.gather(offset_field, -1, gather_index).squeeze(-1)
    coordinate = torch.stack((column, row), dim=-1).to(offset.dtype) + offset
    stride = config.image_size / width
    xy = (coordinate + 0.5) * stride - 0.5
    return {
        "xy": xy,
        "confidence": torch.sigmoid(confidence_logits),
        "peak_score": torch.sigmoid(peak_logits),
        "neighbors_px": neighbors * config.image_size,
    }


def model_resources(model: TinyGridDetector) -> dict:
    """Count Conv/Linear MACs and output storage, not device latency or peak RAM."""
    operations = 0
    handles = []

    def count_operation(module: nn.Module, inputs: tuple, output: Tensor) -> None:
        nonlocal operations

        if isinstance(module, nn.Conv2d):
            per_output = (
                module.in_channels
                // module.groups
                * module.kernel_size[0]
                * module.kernel_size[1]
            )
            operations += output.numel() * per_output
        elif isinstance(module, nn.Linear):
            operations += output.numel() * module.in_features

    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            handles.append(module.register_forward_hook(count_operation))

    previous_training = model.training
    model.eval()

    try:
        with torch.no_grad():
            output = model(
                torch.zeros(1, 3, model.config.image_size, model.config.image_size)
            )
    finally:
        for handle in handles:
            handle.remove()

        model.train(previous_training)

    return {
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "conv_linear_macs": operations,
        "float32_output_bytes": sum(
            value.numel() * value.element_size() for value in output
        ),
        "output_shapes": [list(value.shape) for value in output],
        "input_size": model.config.image_size,
        "grid_rows": model.config.rows,
        "grid_cols": model.config.cols,
        "mac_scope": "Conv2d and Linear only; excludes normalization and activations",
    }


def save_checkpoint(path: str | Path, model: TinyGridDetector, metadata: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(
        {
            "schema_version": 1,
            "config": model.config.to_dict(),
            "state_dict": model.state_dict(),
            "metadata": metadata,
        },
        temporary,
    )
    temporary.replace(path)


def load_checkpoint(path: str | Path) -> tuple[TinyGridDetector, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if checkpoint["schema_version"] != 1:
        raise ValueError("Unsupported detector checkpoint schema")

    config = DetectorConfig(**checkpoint["config"])
    model = TinyGridDetector(config)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, checkpoint["metadata"]


def predict(model: TinyGridDetector, image: np.ndarray) -> dict[str, np.ndarray]:
    image = as_float_image(image)

    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("The detector requires RGB input")

    size = model.config.image_size
    resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(
        np.ascontiguousarray(resized.transpose(2, 0, 1))
    ).unsqueeze(0)
    model.eval()

    with torch.no_grad():
        decoded = decode_torch(model(tensor), model.config)

    values = {key: value[0].cpu().numpy() for key, value in decoded.items()}
    values["xy"] = resize_points(values["xy"], (size, size), image.shape[:2])
    neighbor_scale = np.array(image.shape[1::-1]) / size
    values["neighbors_px"] = values["neighbors_px"].reshape(-1, 2, 2) * neighbor_scale
    return values

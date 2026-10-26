"""Compact fully convolutional indexed heatmaps with subpixel and graph heads."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from oneshotscan.geometry.grid import GridSpec, resize_points
from oneshotscan.markers.input_encoding import prepare_detector_image
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.markers.quantization import (
    QuantizableConv2d,
    QuantizableLinear,
    fake_quantize_activation,
    fake_quantize_weight,
)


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
    architecture: str = "legacy"
    confidence_output: str = "logits"
    heatmap_floor: float | None = None
    anchor_guidance: bool = False
    anchor_sigma_cells: float = 2.0
    topology_output: str = "global"
    reference_tokens: bool = False
    global_image_size: int | None = None

    def __post_init__(self) -> None:
        # JSON-backed configurations restore sequences as lists. Canonicalize
        # them before exact architecture comparisons during fine-tuning.
        object.__setattr__(self, "context_dilations", tuple(self.context_dilations))
        GridSpec(self.rows, self.cols)

        if not isinstance(self.reference_tokens, bool):
            raise ValueError("Reference token preprocessing must be a boolean")

        if self.architecture not in {"legacy", "pyramid"}:
            raise ValueError("Architecture must be legacy or pyramid")

        if self.global_image_size is not None:
            if (
                isinstance(self.global_image_size, bool)
                or not isinstance(self.global_image_size, int)
                or self.global_image_size < 32
                or self.global_image_size % 8
                or self.global_image_size >= self.image_size
            ):
                raise ValueError(
                    "Global input must be a smaller multiple of eight, at least 32"
                )

            if (
                self.architecture != "pyramid"
                or self.anchor_guidance
                or self.reference_tokens
            ):
                raise ValueError(
                    "Global/detail branches require a raw-RGB pyramid without anchors"
                )

        if self.topology_output not in {"global", "local-pitch", "dense-pitch"}:
            raise ValueError(
                "Topology output must be global, local-pitch or dense-pitch"
            )

        if self.topology_output != "global" and (
            self.architecture != "pyramid" or not self.use_topology
        ):
            raise ValueError("Local pitch requires a pyramid topology head")

        if self.topology_output == "dense-pitch" and self.anchor_guidance:
            raise ValueError(
                "Dense pitch and spatial-anchor wire outputs are separate modes"
            )

        if self.confidence_output not in {"logits", "probability"}:
            raise ValueError("Confidence output must be logits or probability")

        if self.heatmap_floor is not None and (
            not np.isfinite(self.heatmap_floor) or self.heatmap_floor >= 0
        ):
            raise ValueError("Heatmap floor must be finite and negative")

        if self.anchor_guidance and (
            self.architecture != "pyramid" or self.head_size % 4
        ):
            raise ValueError("Spatial anchors require a pyramid head divisible by four")

        if not np.isfinite(self.anchor_sigma_cells) or self.anchor_sigma_cells <= 0:
            raise ValueError("Anchor uncertainty must be finite and positive")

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
    def head_stride(self) -> int:
        return 4 if self.architecture == "pyramid" else 8

    @property
    def context_head_size(self) -> int:
        return (self.global_image_size or self.image_size) // self.head_stride

    @property
    def head_size(self) -> int:
        return self.image_size // self.head_stride

    def to_dict(self) -> dict:
        return asdict(self)


class ConvNorm(nn.Module):
    quantization_aware = False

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
        if self.training and self.quantization_aware:
            scale = self.norm.weight / torch.sqrt(self.norm.running_var + self.norm.eps)
            weight = self.conv.weight * scale[:, None, None, None]
            bias = self.norm.bias - self.norm.running_mean * scale
            result = F.conv2d(
                fake_quantize_activation(inputs),
                fake_quantize_weight(weight),
                bias,
                stride=self.conv.stride,
                padding=self.conv.padding,
                dilation=self.conv.dilation,
                groups=self.conv.groups,
            )
            return fake_quantize_activation(self.activation(result))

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
        offset_channels = 2 if config.architecture == "pyramid" else 2 * count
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
        self.pyramid_fusion = (
            ConvNorm(channels + 24, channels, kernel=1)
            if config.architecture == "pyramid"
            else None
        )
        self.pyramid_refine = (
            SeparableBlock(channels, channels)
            if config.architecture == "pyramid"
            else None
        )
        self.fusion = ConvNorm(channels + 2, channels, kernel=1)
        self.detail_stem = (
            ConvNorm(3, 16, stride=2) if config.global_image_size is not None else None
        )
        self.detail_downsample = (
            SeparableBlock(16, 24, stride=2)
            if config.global_image_size is not None
            else None
        )
        self.detail_projection = (
            QuantizableConv2d(24, channels, 1)
            if config.global_image_size is not None
            else None
        )

        if self.detail_projection is not None:
            # Start as the existing global predictor. The independent detail
            # stem receives gradients after this residual projection opens.
            nn.init.zeros_(self.detail_projection.weight)
            nn.init.zeros_(self.detail_projection.bias)

        self.heatmap_head = QuantizableConv2d(channels, count, 1)
        self.offset_head = (
            QuantizableConv2d(channels, offset_channels, 1)
            if config.use_offsets
            else None
        )
        self.confidence_head = (
            QuantizableConv2d(channels, count, 1)
            if config.architecture == "pyramid"
            else QuantizableLinear(channels, count)
        )
        self.topology_head = None

        if config.use_topology:
            self.topology_head = (
                QuantizableConv2d(channels, 4, 1)
                if config.topology_output != "global"
                else QuantizableLinear(channels, 4 * count)
            )

        self.register_buffer(
            "coordinates", self._coordinate_channels(), persistent=False
        )
        self.anchor_head = (
            QuantizableLinear(channels * 16, count * 2)
            if config.anchor_guidance
            else None
        )
        self.register_buffer(
            "anchor_coordinates", self._anchor_coordinates(), persistent=False
        )

        if self.anchor_head is not None:
            nn.init.zeros_(self.anchor_head.weight)
            nominal = torch.from_numpy(config.spec.uv().astype(np.float32))

            with torch.no_grad():
                self.anchor_head.bias.copy_((0.1 + 0.8 * nominal).flatten())

        nn.init.constant_(self.heatmap_head.bias, -2.19)

        if self.offset_head is not None:
            nn.init.zeros_(self.offset_head.weight)
            nn.init.zeros_(self.offset_head.bias)

    def _anchor_coordinates(self) -> Tensor:
        row, column = torch.meshgrid(
            torch.arange(self.config.head_size),
            torch.arange(self.config.head_size),
            indexing="ij",
        )
        centers = torch.stack((column, row), dim=0).float()
        return (
            (centers + 0.5) * self.config.head_stride - 0.5
        ) / self.config.image_size

    def _coordinate_channels(self) -> Tensor:
        size = self.config.context_head_size
        row, column = torch.meshgrid(
            torch.linspace(-1.0, 1.0, size),
            torch.linspace(-1.0, 1.0, size),
            indexing="ij",
        )
        return torch.stack((column, row), dim=0).unsqueeze(0)

    def forward_features(self, image: Tensor) -> Tensor:
        """Return spatial features shared by the detector's prediction heads."""
        if not torch.jit.is_tracing():
            if image.ndim != 4 or image.shape[1:] != (
                3,
                self.config.image_size,
                self.config.image_size,
            ):
                raise ValueError("Input must be NCHW RGB at the configured input size")

        context_image = image

        if self.config.global_image_size is not None:
            context_image = F.interpolate(
                image,
                size=(self.config.global_image_size, self.config.global_image_size),
                mode="bilinear",
                align_corners=False,
            )

        feature = self.stem(context_image)
        fine_feature = self.downsample[0](feature)
        feature = self.downsample[1](fine_feature)

        for block in self.context:
            feature = block(feature)

        if self.pyramid_fusion is not None:
            upsampled = F.interpolate(
                feature,
                size=(self.config.context_head_size, self.config.context_head_size),
                mode="bilinear",
                align_corners=False,
            )
            feature = self.pyramid_fusion(torch.cat((fine_feature, upsampled), dim=1))
            feature = self.pyramid_refine(feature)

        coordinate_channels = self.coordinates.expand(image.shape[0], -1, -1, -1)
        feature = self.fusion(torch.cat((feature, coordinate_channels), dim=1))

        if self.detail_stem is not None:
            detail = self.detail_downsample(self.detail_stem(image))
            feature = F.interpolate(
                feature,
                size=(self.config.head_size, self.config.head_size),
                mode="bilinear",
                align_corners=False,
            )
            feature = torch.clamp(feature + self.detail_projection(detail), 0.0, 6.0)

        return feature

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        feature = self.forward_features(image)
        heatmap = self.heatmap_head(feature)
        anchors = None

        if self.anchor_head is not None:
            factor = self.config.head_size // 4
            spatial_feature = F.avg_pool2d(
                feature, kernel_size=factor, stride=factor
            ).flatten(1)
            anchors = self.anchor_head(spatial_feature).reshape(
                -1, self.config.spec.count, 2
            )
            sigma = (
                self.config.anchor_sigma_cells
                * self.config.head_stride
                / self.config.image_size
            )
            delta = (
                self.anchor_coordinates[None, None] - anchors[..., None, None]
            ) / sigma
            # Bound intermediate ranges before squaring so INT8 retains local
            # precision. Distant peaks still receive a finite negative prior.
            delta = delta.clamp(-3.0, 3.0)
            heatmap = heatmap - 0.5 * delta.square().sum(dim=2)

        if self.config.heatmap_floor is not None:
            heatmap = heatmap.clamp_min(self.config.heatmap_floor)

        pooled = torch.mean(feature, dim=(2, 3))

        if self.config.architecture == "pyramid":
            confidence_field = self.confidence_head(feature).flatten(2)
            peak_indices = heatmap.detach().flatten(2).argmax(dim=-1, keepdim=True)
            confidence = torch.gather(confidence_field, -1, peak_indices).squeeze(-1)
        else:
            confidence = self.confidence_head(pooled)

        confidence = (
            confidence / self.config.confidence_temperature
            + self.config.confidence_bias
        )

        if self.config.confidence_output == "probability":
            confidence = torch.sigmoid(confidence)

        if self.offset_head is None:
            if self.config.architecture == "pyramid":
                offsets = heatmap[:, :2] * 0.0
            else:
                offsets = torch.repeat_interleave(heatmap, 2, dim=1) * 0.0
        else:
            offsets = 0.5 * torch.tanh(self.offset_head(feature))

        if self.topology_head is None:
            neighbors = (
                pooled[:, :1].unsqueeze(-1).expand(-1, self.config.spec.count, 4) * 0.0
            )
        elif self.config.topology_output == "dense-pitch":
            neighbors = self.topology_head(feature)
        elif self.config.topology_output == "local-pitch":
            local_field = self.topology_head(feature).flatten(2)
            local_index = peak_indices.transpose(1, 2).expand(-1, 4, -1)
            neighbors = torch.gather(local_field, -1, local_index).transpose(1, 2)
        else:
            neighbors = self.topology_head(pooled).reshape(
                -1, self.config.spec.count, 4
            )

        if anchors is not None:
            neighbors = torch.cat((neighbors, anchors), dim=-1)

        return heatmap, offsets, confidence, neighbors


def sample_tensor_field(field: Tensor, xy: Tensor, image_hw: tuple[int, int]) -> Tensor:
    """Bilinear field samples using gather, with deterministic CUDA backward."""
    if (
        field.ndim != 4
        or xy.ndim != 3
        or xy.shape[0] != field.shape[0]
        or xy.shape[-1] != 2
        or min(*image_hw, *field.shape[-2:]) < 2
    ):
        raise ValueError(
            "Field sampling requires NCHW fields and batch/point/xy queries"
        )

    scale = xy.new_tensor((field.shape[-1], field.shape[-2])) / xy.new_tensor(
        image_hw[::-1]
    )
    location = (xy + 0.5) * scale - 0.5
    x = location[..., 0].clamp(0, field.shape[-1] - 1)
    y = location[..., 1].clamp(0, field.shape[-2] - 1)
    x0 = x.floor().long()
    y0 = y.floor().long()
    x1 = (x0 + 1).clamp_max(field.shape[-1] - 1)
    y1 = (y0 + 1).clamp_max(field.shape[-2] - 1)
    dx = x - x0.to(x.dtype)
    dy = y - y0.to(y.dtype)
    flat = field.flatten(2)
    result = field.new_zeros(xy.shape[0], xy.shape[1], field.shape[1])

    for column, row, weight in (
        (x0, y0, (1 - dx) * (1 - dy)),
        (x1, y0, dx * (1 - dy)),
        (x0, y1, (1 - dx) * dy),
        (x1, y1, dx * dy),
    ):
        index = (row * field.shape[-1] + column)[:, None].expand(-1, field.shape[1], -1)
        values = torch.gather(flat, -1, index).transpose(1, 2)
        result = result + values * weight[..., None]

    return result


def indexed_offset_fields(offsets: Tensor, count: int) -> Tensor:
    batch, channels, height, width = offsets.shape

    if channels == 2:
        return offsets[:, None].expand(-1, count, -1, -1, -1)

    if channels != 2 * count:
        raise ValueError("Offsets must be shared xy or one xy pair per node")

    return offsets.reshape(batch, count, 2, height, width)


def decode_torch(
    output: tuple[Tensor, Tensor, Tensor, Tensor],
    config: DetectorConfig,
) -> dict[str, Tensor]:
    heatmap, offsets, confidence_logits, auxiliary = output
    batch, count, height, width = heatmap.shape
    flat = heatmap.reshape(batch, count, -1)
    peak_logits, flat_index = torch.max(flat, dim=-1)
    row = torch.div(flat_index, width, rounding_mode="floor")
    column = flat_index % width
    offset_field = indexed_offset_fields(offsets, count).reshape(
        batch, count, 2, height * width
    )
    gather_index = flat_index[:, :, None, None].expand(-1, -1, 2, 1)
    offset = torch.gather(offset_field, -1, gather_index).squeeze(-1)
    coordinate = torch.stack((column, row), dim=-1).to(offset.dtype) + offset
    stride = config.image_size / width
    xy = (coordinate + 0.5) * stride - 0.5

    if config.topology_output == "dense-pitch":
        # Preserve the raw NCHW wire tensor. Sampled node vectors are a
        # separate public compatibility view; they never replace the field.
        if auxiliary.shape != (batch, 4, height, width):
            raise ValueError(
                "Dense-pitch artifacts must expose an NCHW four-channel field"
            )

        field_index = flat_index[:, None].expand(-1, 4, -1)
        neighbor_vectors = torch.gather(
            auxiliary.flatten(2), -1, field_index
        ).transpose(1, 2)
    else:
        if config.anchor_guidance and auxiliary.shape[-1] != 6:
            raise ValueError(
                "Spatial-anchor artifacts must expose six auxiliary values"
            )

        neighbor_vectors = auxiliary[..., :4]

    result = {
        "xy": xy,
        "confidence": (
            confidence_logits
            if config.confidence_output == "probability"
            else torch.sigmoid(confidence_logits)
        ),
        "peak_score": torch.sigmoid(peak_logits),
        "neighbors_px": neighbor_vectors * config.image_size,
    }

    if config.topology_output == "dense-pitch":
        result["pitch_field_px"] = auxiliary * config.image_size

    if config.anchor_guidance:
        result["anchors_px"] = auxiliary[..., 4:] * config.image_size

    return result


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
            device = next(model.parameters()).device
            output = model(
                torch.zeros(
                    1,
                    3,
                    model.config.image_size,
                    model.config.image_size,
                    device=device,
                )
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
        "architecture": model.config.architecture,
        "head_stride": model.config.head_stride,
        "global_image_size": model.config.global_image_size,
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
    resized = prepare_detector_image(
        image, size, reference_tokens=model.config.reference_tokens
    )
    tensor = torch.from_numpy(
        np.ascontiguousarray(resized.transpose(2, 0, 1))
    ).unsqueeze(0)
    tensor = tensor.to(next(model.parameters()).device)
    model.eval()

    with torch.no_grad():
        decoded = decode_torch(model(tensor), model.config)

    values = {key: value[0].cpu().numpy() for key, value in decoded.items()}
    values["xy"] = resize_points(values["xy"], (size, size), image.shape[:2])
    neighbor_scale = np.array(image.shape[1::-1]) / size
    values["neighbors_px"] = values["neighbors_px"].reshape(-1, 2, 2) * neighbor_scale
    values["neighbor_semantics"] = model.config.topology_output

    if "pitch_field_px" in values:
        values["pitch_field_px"] *= np.tile(neighbor_scale, 2)[:, None, None]

    if "anchors_px" in values:
        values["anchors_px"] = resize_points(
            values["anchors_px"], (size, size), image.shape[:2]
        )

    return values

"""Training-only fake quantization for folded convolution and head weights."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def fake_quantize_weight(weight: Tensor) -> Tensor:
    axes = tuple(range(1, weight.ndim))
    scale = weight.detach().abs().amax(dim=axes).clamp_min(1e-8) / 127
    zero = torch.zeros_like(scale, dtype=torch.int32)
    return torch.fake_quantize_per_channel_affine(weight, scale, zero, 0, -127, 127)


def fake_quantize_activation(value: Tensor) -> Tensor:
    lower = value.detach().amin().clamp_max(0)
    upper = value.detach().amax().clamp_min(0)
    scale = ((upper - lower) / 255).clamp_min(1e-8)
    zero = torch.round(-lower / scale).clamp(0, 255).to(torch.int32)
    return torch.fake_quantize_per_tensor_affine(value, scale, zero, 0, 255)


class QuantizableConv2d(nn.Conv2d):
    quantization_aware = False

    def forward(self, inputs: Tensor) -> Tensor:
        if self.training and self.quantization_aware:
            result = self._conv_forward(
                fake_quantize_activation(inputs),
                fake_quantize_weight(self.weight),
                self.bias,
            )
            return fake_quantize_activation(result)

        return super().forward(inputs)


class QuantizableLinear(nn.Linear):
    quantization_aware = False

    def forward(self, inputs: Tensor) -> Tensor:
        if self.training and self.quantization_aware:
            result = F.linear(
                fake_quantize_activation(inputs),
                fake_quantize_weight(self.weight),
                self.bias,
            )
            return fake_quantize_activation(result)

        return super().forward(inputs)


def configure_fake_quantization(model: nn.Module, enabled: bool) -> None:
    for module in model.modules():
        if hasattr(module, "quantization_aware"):
            module.quantization_aware = enabled

    # This approximates integer arithmetic during fine-tuning. Actual TFLite
    # calibration, graph auditing and accuracy checks remain mandatory.

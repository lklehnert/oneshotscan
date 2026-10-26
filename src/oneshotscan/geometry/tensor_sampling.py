"""Differentiable field sampling for geometric training losses."""

import torch
from torch import Tensor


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

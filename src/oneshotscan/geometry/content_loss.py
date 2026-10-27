"""Training-only alignment of source content under two sampling maps."""

import torch
from torch import Tensor
from torch.nn import functional as F

from oneshotscan.geometry.tensor_sampling import sample_tensor_field


def _sample_page(field: Tensor, xy: Tensor, output_size: int) -> Tensor:
    locations = F.interpolate(
        xy, size=(output_size, output_size), mode="bilinear", align_corners=True
    )
    scale = locations.new_tensor((field.shape[-1] - 1, field.shape[-2] - 1))
    queries = locations.flatten(2).transpose(1, 2) * scale
    samples = sample_tensor_field(field, queries, field.shape[-2:])
    return samples.transpose(1, 2).reshape(
        field.shape[0], field.shape[1], output_size, output_size
    )


def _capture_mean(error: Tensor, weight: Tensor) -> Tensor:
    weighted = (error * weight).flatten(1).sum(1)
    support = weight.expand_as(error).flatten(1).sum(1)
    return (weighted / support.clamp_min(1)).mean()


def _difference(error: Tensor) -> Tensor:
    # Subtract the smoothing constant so identical maps have exactly zero loss.
    return (error.square() + 1e-6).sqrt() - 1e-3


def content_alignment_loss(
    image: Tensor,
    prediction: Tensor,
    target: Tensor,
    label_support: Tensor,
    *,
    output_size: int = 256,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compare the same photograph sampled by predicted and reference geometry.

    The reference map and support are training labels. Both content fields use
    detached source RGB, so gradients update geometry alone. Support is evaluated
    at reference locations only: moving a prediction outside the page cannot
    remove a scored pixel. Coordinate and topology losses must remain active.
    """
    if type(output_size) is not int or not 16 <= output_size <= 512 or output_size % 4:
        raise ValueError("Content output size must be a multiple of four in [16, 512]")

    if (
        image.ndim != 4
        or image.shape[1] != 3
        or min(image.shape[-2:]) < 2
        or prediction.ndim != 4
        or prediction.shape[1] != 2
        or prediction.shape != target.shape
        or prediction.shape[0] != image.shape[0]
        or min(prediction.shape[-2:]) < 2
        or label_support.shape != (image.shape[0], 1, *image.shape[-2:])
    ):
        raise ValueError("Content alignment requires RGB, paired XY maps and support")

    source = image.detach()
    reference_xy = target.detach()
    predicted_page = _sample_page(source, prediction, output_size)
    reference_page = _sample_page(source, reference_xy, output_size).detach()
    reference_support = _sample_page(
        label_support.detach().to(source.dtype), reference_xy, output_size
    )
    dense_reference = F.interpolate(
        reference_xy,
        size=(output_size, output_size),
        mode="bilinear",
        align_corners=True,
    )
    inside = ((dense_reference >= 0) & (dense_reference <= 1)).all(1, keepdim=True)
    support = ((reference_support >= 0.999) & inside).to(source.dtype)
    intensity_losses = []
    gradient_losses = []

    for factor in (1, 2, 4):
        predicted = F.avg_pool2d(predicted_page, factor)
        reference = F.avg_pool2d(reference_page, factor)
        valid = (F.avg_pool2d(support, factor) >= 0.999).to(source.dtype)
        gray = reference.mean(1, keepdim=True)
        local_mean = F.avg_pool2d(gray, 5, stride=1, padding=2)
        contrast = (gray - local_mean).abs()
        importance = 1 + 3 * (contrast / 0.1).clamp(0, 1)
        weight = valid * importance
        intensity_losses.append(
            _capture_mean(_difference(predicted - reference), weight)
        )

        for axis in (-1, -2):
            predicted_difference = predicted.diff(dim=axis)
            reference_difference = reference.diff(dim=axis)
            paired_weight = (
                weight[..., 1:] * valid[..., :-1]
                if axis == -1
                else weight[..., 1:, :] * valid[..., :-1, :]
            )
            gradient_losses.append(
                _capture_mean(
                    _difference(predicted_difference - reference_difference),
                    paired_weight,
                )
            )

    intensity = torch.stack(intensity_losses).mean()
    gradients = torch.stack(gradient_losses).mean()
    loss = intensity + 0.5 * gradients
    return loss, {"content_intensity": intensity, "content_gradients": gradients}

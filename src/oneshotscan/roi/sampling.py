"""Reproducible image-coordinate queries with foreground-wide coverage."""

import math

import torch


def sample_image_queries(
    heatmap,
    mask,
    count,
    *,
    uniform_fraction=0.25,
    generator=None,
    jitter=True,
):
    """Mix uniform foreground pixels with learned importance, never annotations.

    Coordinates use the closed normalized foreground image frame. Jitter stays
    in each selected pixel's nearest-neighbor cell, including at image edges.
    """
    scores = torch.as_tensor(heatmap, device="cpu", dtype=torch.float32)
    inside = torch.as_tensor(mask, device="cpu", dtype=torch.bool)

    if scores.ndim == 2:
        scores = scores[None]
        inside = inside[None]

    if (
        scores.ndim != 3
        or scores.shape != inside.shape
        or min(scores.shape[-2:]) < 2
        or not isinstance(count, int)
        or isinstance(count, bool)
        or count < 1
        or not math.isfinite(uniform_fraction)
        or not 0.05 <= uniform_fraction <= 1
        or not torch.isfinite(scores).all()
        or (scores[~inside] != 0).any()
        or (scores[inside] <= 0).any()
        or not inside.flatten(1).any(1).all()
    ):
        raise ValueError(
            "Queries need positive foreground scores, zero outside and coverage"
        )

    flat_mask = inside.flatten(1).float()
    flat_scores = scores.flatten(1)
    uniform = flat_mask / flat_mask.sum(1, keepdim=True)
    importance = flat_scores / flat_scores.sum(1, keepdim=True)
    probability = uniform_fraction * uniform + (1 - uniform_fraction) * importance
    indices = torch.multinomial(
        probability, count, replacement=True, generator=generator
    )
    height, width = scores.shape[-2:]
    pixels = torch.stack((indices % width, indices // width), dim=-1).float()

    if jitter:
        pixels += torch.rand(pixels.shape, generator=generator) - 0.5

    pixels[..., 0].clamp_(0, width - 1)
    pixels[..., 1].clamp_(0, height - 1)
    return pixels / pixels.new_tensor([width - 1, height - 1])

"""Pixel-extent coordinates and shared RGB preparation for the C4 experiment."""

import numpy as np
import torch
from torch.nn import functional as F


NORMALIZATION = "pixel-extent: p=(x+0.5)/size; x=p*size-0.5"


def prepare_images(images, edge):
    """Resize batched RGB identically during training and native inference."""
    if (
        images.ndim != 4
        or images.shape[1] != 3
        or min(images.shape[-2:]) < 2
        or not images.is_floating_point()
        or type(edge) is not int
        or edge < 2
    ):
        raise ValueError("Image preparation requires batched floating-point RGB")

    if not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
        raise ValueError("RGB values must be finite and lie in [0, 1]")

    return F.interpolate(
        images,
        size=(edge, edge),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )


def corner_to_extent(mapping, analysis_edge=640):
    """Convert cached endpoint-normalized source positions to pixel extents."""
    mapping = np.asarray(mapping)

    if (
        mapping.shape[-1:] != (2,)
        or not np.isfinite(mapping).all()
        or type(analysis_edge) is not int
        or analysis_edge < 2
    ):
        raise ValueError("Expected finite source coordinates and an analysis edge")

    return (mapping * (analysis_edge - 1) + 0.5) / analysis_edge


def extent_to_native(mapping, source_hw):
    """Decode positions using the original photograph's pixel-center axes."""
    mapping = np.asarray(mapping)
    source_hw = np.asarray(source_hw)

    if (
        mapping.shape[-1:] != (2,)
        or not np.isfinite(mapping).all()
        or source_hw.shape != (2,)
        or not np.isfinite(source_hw).all()
        or (source_hw < 2).any()
    ):
        raise ValueError("Expected finite source positions and image dimensions")

    return mapping * source_hw[::-1] - 0.5

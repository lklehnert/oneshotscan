"""Pixel-center conversions for square RGB analysis frames."""

import numpy as np


def _coordinates_and_size(points, source_hw, analysis_edge):
    coordinates = np.asarray(points, dtype=np.float64)

    if (
        coordinates.ndim < 2
        or coordinates.shape[-1] != 2
        or not np.isfinite(coordinates).all()
        or len(source_hw) != 2
        or any(type(size) is not int or size < 2 for size in source_hw)
        or type(analysis_edge) is not int
        or analysis_edge < 2
    ):
        raise ValueError("Finite xy coordinates and valid image dimensions are required")

    return coordinates, np.asarray(source_hw[::-1], dtype=np.float64)


def source_to_analysis_grid(points, source_hw, analysis_edge):
    """Map source pixel centers to corner-aligned normalized analysis coordinates."""
    coordinates, source_wh = _coordinates_and_size(points, source_hw, analysis_edge)
    resized = (coordinates + 0.5) * (analysis_edge / source_wh) - 0.5
    return resized * (2 / (analysis_edge - 1)) - 1


def analysis_grid_to_source(points, source_hw, analysis_edge):
    """Undo the half-pixel resize transform without clipping the page boundary."""
    coordinates, source_wh = _coordinates_and_size(points, source_hw, analysis_edge)
    resized = (coordinates + 1) * ((analysis_edge - 1) / 2)
    return (resized + 0.5) * (source_wh / analysis_edge) - 0.5

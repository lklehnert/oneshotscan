"""Draw predicted geometry after inference without changing scanner inputs."""

import numpy as np
from PIL import Image, ImageDraw


def prediction_overlay(image, boundary, grid):
    preview = Image.fromarray(np.rint(image * 255).clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(preview)

    for row in grid[::3]:
        draw.line([tuple(point) for point in row], fill=(230, 0, 180), width=1)

    for column in grid[:, ::3].transpose(1, 0, 2):
        draw.line([tuple(point) for point in column], fill=(230, 0, 180), width=1)

    contour = boundary[:: max(1, len(boundary) // 160)]
    draw.line(
        [tuple(point) for point in contour] + [tuple(contour[0])], fill=(0, 220, 40)
    )
    return preview

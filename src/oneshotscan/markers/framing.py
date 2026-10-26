"""Explicit camera-specific framing for cropped UVDoc marker exposures."""

from collections.abc import Callable
import hashlib
from pathlib import Path

import numpy as np

from oneshotscan.geometry.resample import as_float_image


INPUT_FRAMES = ("native", "uvdoc-canvas")
CANVAS_HW = (1920, 1080)
CANVAS_PROFILE = "uvdoc-centered-native-crop-v1"


def framing_receipt(input_frame: str) -> dict:
    if input_frame not in INPUT_FRAMES:
        raise ValueError("Input frame must be native or uvdoc-canvas")

    return {
        "input_frame": input_frame,
        "profile": CANVAS_PROFILE if input_frame == "uvdoc-canvas" else None,
        "canvas_hw": list(CANVAS_HW) if input_frame == "uvdoc-canvas" else None,
        "padding": (
            "boundary-median RGB; centered; no rescaling"
            if input_frame == "uvdoc-canvas"
            else None
        ),
        "scope": (
            "UVDoc portrait camera and unchanged native pixel scale"
            if input_frame == "uvdoc-canvas"
            else "unchanged input framing"
        ),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "document_rgb_modified": False,
        "inside_neural_graph": False,
    }


def predict_marker_image(
    predictor: Callable[[np.ndarray], dict],
    image: np.ndarray,
    *,
    input_frame: str = "native",
    topology_output: str = "global",
) -> dict:
    """Infer from pixels, then translate point outputs back to the input crop.

    The optional canvas restores the training camera's framing without changing
    the crop's pixel scale. Displacement vectors retain their original units.
    Spatially dense output fields need a separate coordinate-domain transform
    and are deliberately unsupported by this camera-specific profile.
    """
    if input_frame not in INPUT_FRAMES:
        raise ValueError("Input frame must be native or uvdoc-canvas")

    if input_frame == "native":
        return predictor(image)

    if topology_output != "global":
        raise ValueError("UVDoc canvas framing requires global coarse vectors")

    image = as_float_image(image)

    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("UVDoc canvas framing requires an RGB marker image")

    height, width = image.shape[:2]

    if min(height, width) < 2 or height > CANVAS_HW[0] or width > CANVAS_HW[1]:
        raise ValueError(
            "UVDoc canvas framing needs a native-scale crop within 1920x1080"
        )

    top = (CANVAS_HW[0] - height) // 2
    left = (CANVAS_HW[1] - width) // 2
    canvas = image

    if (height, width) != CANVAS_HW:
        border = np.concatenate((image[0], image[-1], image[:, 0], image[:, -1]))
        background = np.median(border, axis=0)
        canvas = np.broadcast_to(background, (*CANVAS_HW, 3)).copy()
        canvas[top : top + height, left : left + width] = image

    prediction = dict(predictor(canvas))

    if "pitch_field_px" in prediction:
        raise ValueError("UVDoc canvas framing does not translate dense fields")

    for key in ("xy", "anchors_px"):
        if key not in prediction:
            continue

        points = np.asarray(prediction[key])

        if points.ndim != 2 or points.shape[-1] != 2:
            raise ValueError("Canvas point outputs must have shape (nodes, xy)")

        prediction[key] = points - np.asarray([left, top])

    return prediction
